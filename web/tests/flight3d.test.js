import test from "node:test";
import assert from "node:assert/strict";
import { ballFlight, flightAt } from "../src/lib/flight3d.js";

const bowl = { path: Array.from({ length: 12 }, (_, i) => ({ t: 1 + i * 0.05, x: 0.1, y: 1.9 - i * 0.15, z: 12 - i })), bounce: { t: 1.45, x: 0.1, y: 0.04, z: 3 } };
const shot = { path: Array.from({ length: 10 }, (_, i) => ({ t: i * 0.1, x: i * 2, y: 0.6 + i * 0.3 - i * i * 0.04, z: 1 + i })), angleDeg: 60 };
const hit = { contact: true, contactT: 1.5, angleDeg: 60, carry: 20, runs: 1, runDetail: { rollM: 10 }, track: { bowl, shot } };

test("delivery, bounce, bat, landing and roll play in order on one clock", () => {
  const f = ballFlight(hit);
  assert.deepEqual(f.marks.map((m) => m.key), ["start", "bounce", "bat", "land"]);
  assert.ok(f.points.every((p, i) => !i || p.t >= f.points[i - 1].t));
  assert.ok(Math.abs(f.marks[2].t - 0.5) < 1e-9);
  assert.equal(f.points.at(-1).phase, "roll");
});

test("a right-hander's off side is on the left of the bowler's-end view, a left-hander's on the right", () => {
  assert.ok(flightAt(ballFlight(hit).points, 1.3).x < 0);
  const left = { ...hit, track: { bowl, shot: { ...shot, path: shot.path.map((p) => ({ ...p, x: -p.x })) } } };
  assert.ok(ballFlight(left, { hand: "left" }).points.at(-1).x > 0);
});

test("a miss shows the delivery and no shot", () => {
  const f = ballFlight({ ...hit, missed: true, contactT: null });
  assert.equal(f.hasShot, false);
  assert.ok(f.points.every((p) => p.phase === "bowl"));
});

test("no landing or roll is drawn when the distance is not trusted", () => {
  const f = ballFlight({ ...hit, carry: null, carryUnavailable: true, runs: null, track: { bowl, shot: { ...shot, carryUnavailable: true } } });
  assert.ok(!f.marks.some((m) => m.key === "land"));
  assert.ok(!f.points.some((p) => p.phase === "roll"));
});

test("nothing tracked gives no flight", () => {
  assert.equal(ballFlight({ contact: false }), null);
  assert.equal(ballFlight(null), null);
});
