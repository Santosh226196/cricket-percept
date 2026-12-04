import test from "node:test";
import assert from "node:assert/strict";
import { bowlReport } from "../src/lib/pitch.js";
import { battingAngles, bowlingAngles } from "../src/lib/angles.js";
import { analyseDelivery } from "../src/lib/delivery.js";

const G = 9.81, R = 0.0357, DT = 1 / 120;

/** Release 2.2 m high, 30 m/s, bounces at z = 6 m, then carries on to the stumps. */
function delivery({ xRelease = 0.3, xBounce = 0.05, xStumps = 0, bounceUp = 0.55 } = {}) {
  const tb = (20.12 - 6) / 30;
  const vy0 = (R - 2.2 + 0.5 * G * tb * tb) / tb;
  const pts = [];
  for (let t = 0; t < tb; t += DT) {
    pts.push({ t, x: xRelease + (xBounce - xRelease) * (t / tb), y: 2.2 + vy0 * t - 0.5 * G * t * t, z: 20.12 - 30 * t });
  }
  const vIn = vy0 - G * tb;
  const vUp = -vIn * bounceUp;
  const tPost = 6 / 30;
  for (let s = DT; s < tPost; s += DT) {
    pts.push({ t: tb + s, x: xBounce + (xStumps - xBounce) * (s / tPost), y: R + vUp * s - 0.5 * G * s * s, z: 6 - 30 * s });
  }
  return pts;
}

test("bowling angles: release, entry, bounce, approach and stumps prediction", () => {
  const world = delivery();
  const bowl = bowlReport(world, { hand: "right" });
  const a = bowlingAngles(bowl, world, { hand: "right" });
  assert.ok(a, "angles computed");
  assert.ok(Math.abs(a.releaseHeightM - 2.2) < 0.01);
  assert.equal(a.releaseCm, 30);
  assert.ok(a.releaseDeg > 7 && a.releaseDeg < 11, `release ${a.releaseDeg}`);
  assert.ok(a.entryDeg > a.releaseDeg, "ball dips: entry steeper than average descent");
  assert.ok(a.bounceDeg > 3 && a.bounceDeg < a.entryDeg, `bounce ${a.bounceDeg}`);
  assert.ok(a.approachDeg < 0, "release outside off, bounce near middle = angled in");
  assert.equal(a.stumps.hitting, true);
  assert.match(a.stumps.verdict, /Hitting/);
  assert.equal(a.confidence, "High");
});

test("bowling angles: left-hander mirrors the off side", () => {
  const world = delivery();
  const a = bowlingAngles(bowlReport(world, { hand: "left" }), world, { hand: "left" });
  assert.equal(a.releaseCm, -30);
  assert.ok(a.approachDeg > 0);
});

test("bowling angles: wide line misses, high bounce goes over", () => {
  const wide = delivery({ xBounce: 0.5, xStumps: 0.6 });
  assert.equal(bowlingAngles(bowlReport(wide), wide).stumps.verdict, "Missing off stump");
  const steep = delivery({ bounceUp: 1.6 });
  assert.equal(bowlingAngles(bowlReport(steep), steep).stumps.verdict, "Going over the stumps");
});

test("bowling angles: returns null without a bounce", () => {
  assert.equal(bowlingAngles(null, []), null);
});

test("batting angles from a shot", () => {
  const shot = { direction: { angleDeg: 35.2, side: "off", region: "Cover / extra cover" }, launchAngle: 24, maxHeight: 6.2, flightTime: 2.1, rms: 0.05 };
  const post = Array.from({ length: 12 }, (_, i) => ({ t: i * DT, x: 0, y: 0.9 + i * 0.05, z: 2 + i * 0.2 }));
  const b = battingAngles(shot, post);
  assert.equal(b.shotDeg, 35.2);
  assert.equal(b.launchDeg, 24);
  assert.equal(b.plane, "Lofted");
  assert.equal(b.foot, "Front foot");
  assert.equal(b.contactHeightM, 0.9);
  assert.equal(b.confidence, "High");
});

test("analysed deliveries carry their angles", () => {
  const r = analyseDelivery(delivery(), { side: "bowling", hand: "right" });
  assert.equal(r.ok, true);
  assert.ok(r.ball.angles?.bowl?.entryDeg > 0);
});

test("pace ignores the shot flight after bat contact", () => {
  const G = 9.81, R = 0.0357, DT = 1 / 120;
  const tb = (20.12 - 6) / 30, vy0 = (R - 2.2 + 0.5 * G * tb * tb) / tb, pts = [];
  for (let t = 0; t < tb; t += DT) pts.push({ t, x: 0.3 - 0.25 * (t / tb), y: 2.2 + vy0 * t - 0.5 * G * t * t, z: 20.12 - 30 * t });
  const vUp = -(vy0 - G * tb) * 0.55;
  for (let s = DT; s < 0.13; s += DT) pts.push({ t: tb + s, x: 0.05, y: R + vUp * s - 0.5 * G * s * s, z: 6 - 30 * s });
  const c = { t: tb + 0.13, x: 0.04, y: pts[pts.length - 1].y, z: 2.1 };
  pts.push(c);
  for (let i = 1; i < 40; i++) { const s = i * DT; pts.push({ t: c.t + s, x: c.x - 12 * s, y: c.y + 9 * s - 0.5 * G * s * s, z: c.z + 24 * s }); }
  const r = analyseDelivery(pts, { side: "bowling", hand: "right" });
  assert.equal(r.ok, true);
  assert.ok(r.ball.speed > 95 && r.ball.speed < 120, `pace ${r.ball.speed}`);
});
