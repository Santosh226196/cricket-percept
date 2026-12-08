import test from "node:test";
import assert from "node:assert/strict";
import { broadcastChecks, reanalyseBall, thinWorld } from "../src/lib/broadcast.js";
import { analyseTracks } from "../src/lib/delivery.js";
import { broadcastCall } from "../src/lib/match.js";

const G = 9.81, R = 0.0357, DT = 1 / 120;
function hit(lat = 12) {
  const tb = (20.12 - 6) / 30, vy0 = (R - 2.2 + 0.5 * G * tb * tb) / tb, pts = [];
  for (let t = 0; t < tb; t += DT) pts.push({ t, x: 0.3 - 0.25 * (t / tb), y: 2.2 + vy0 * t - 0.5 * G * t * t, z: 20.12 - 30 * t });
  const vUp = -(vy0 - G * tb) * 0.55;
  for (let s = DT; s < 0.13; s += DT) pts.push({ t: tb + s, x: 0.05, y: R + vUp * s - 0.5 * G * s * s, z: 6 - 30 * s });
  const c = { t: tb + 0.13, x: 0.05, y: pts[pts.length - 1].y, z: 2.1 };
  pts.push(c);
  for (let i = 1; i < 40; i++) { const s = i * DT; pts.push({ t: c.t + s, x: c.x + lat * s, y: c.y + 9 * s - 0.5 * G * s * s, z: c.z + 24 * s, d: 20 * (2.1 / (c.z + 24 * s)) }); }
  return pts;
}

test("re-analysing a ball for the other hand mirrors every label", () => {
  const world = hit(12);
  const r = analyseTracks([world], { side: "batting", hand: "right" });
  const ball = { ...r.ball, worlds: [thinWorld(world)] };
  assert.equal(ball.hand, "right");
  assert.ok(ball.angleDeg > 0);
  const left = reanalyseBall(ball, { hand: "left" });
  assert.equal(left.hand, "left");
  assert.equal(left.id, ball.id);
  assert.ok(Math.abs(left.angleDeg + ball.angleDeg) < 3, `${left.angleDeg} vs ${ball.angleDeg}`);
  assert.equal(left.angles.bowl.releaseCm, -ball.angles.bowl.releaseCm);
  assert.notEqual(left.line, undefined);
});

test("manual run corrections survive re-analysis", () => {
  const world = hit(12);
  const r = analyseTracks([world], { side: "batting", hand: "right" });
  const ball = { ...r.ball, worlds: [thinWorld(world)], runs: 4, runsCorrected: true };
  assert.equal(reanalyseBall(ball, { hand: "left" }).runs, 4);
  assert.equal(reanalyseBall({ id: "x" }, { hand: "left" }), null);
});

test("checks flag impossible pace and hold the ball", () => {
  const res = broadcastChecks({ side: "bowling", hand: "right", lengthM: 6, speed: 240, angles: { bowl: { frames: { pre: 20, post: 8, bounce: "observed" }, releaseHeightM: 2.1 } } });
  assert.equal(res.status, "hold");
  assert.ok(res.checks.some((c) => c.id === "pace" && c.level === "error"));
});

test("checks pass a clean delivery and warn on low frame rate", () => {
  const ok = broadcastChecks({ side: "bowling", hand: "right", lengthM: 6, speed: 128, sampleFps: 60, camera: { end: "bowler", source: "clip" },
    angles: { bowl: { frames: { pre: 20, post: 8, bounce: "observed" }, releaseHeightM: 2.1 } } });
  assert.equal(ok.status, "ready");
  const low = broadcastChecks({ side: "bowling", hand: "right", lengthM: 6, speed: 128, sampleFps: 25 });
  assert.equal(low.status, "check");
});

test("uncertain direction: commentary names only the side", () => {
  const b = { id: 1, side: "batting", speed: 90, shot: "Fine leg", angleDeg: -100, runs: 1,
    directionQuality: { ok: false, lateral: "clear", depth: "weak" } };
  assert.match(broadcastCall(b), /leg side/);
  assert.doesNotMatch(broadcastCall(b), /fine leg/i);
  const res = broadcastChecks({ ...b, contact: true });
  assert.ok(res.checks.some((c) => c.id === "direction" && c.level === "warn"));
});

test("duplicate clip and runs without contact are flagged", () => {
  const res = broadcastChecks({ side: "bowling", hand: "right", runs: 2, contact: false }, { duplicate: true });
  assert.ok(res.checks.some((c) => c.id === "duplicate"));
  assert.ok(res.checks.some((c) => c.id === "runs"));
});

test("player detection confirms or questions bat contact", () => {
  const base = { side: "batting", hand: "right", contact: true, contactT: 0.62, shot: "Cover", angleDeg: 40 };
  const ok = broadcastChecks({ ...base, players: { batter: [1, 2, 3, 4], contact: { t: 0.6, turnDeg: 70 }, ballReachedBatter: true } });
  assert.ok(ok.checks.some((c) => c.id === "contact" && c.level === "ok"));
  const off = broadcastChecks({ ...base, players: { batter: [1, 2, 3, 4], contact: { t: 0.95, turnDeg: 70 }, ballReachedBatter: true } });
  assert.ok(off.checks.some((c) => c.id === "contact" && c.level === "warn"));
  const none = broadcastChecks({ ...base, players: { batter: null } });
  assert.ok(none.checks.some((c) => c.id === "batter" && c.level === "warn"));
  const edge = broadcastChecks({ ...base, contact: false, players: { batter: [1, 2, 3, 4], contact: { t: 0.6, turnDeg: 40 } } });
  assert.ok(edge.checks.some((c) => c.label.includes("changed direction")));
});

test("run reason names the gap on the batter's own side", async () => {
  const { estimateRuns } = await import("../src/lib/match.js");
  const off = estimateRuns({ distance: 44, exitKmh: 100, launchAngle: 20, direction: { angleDeg: 25 } });
  const leg = estimateRuns({ distance: 44, exitKmh: 100, launchAngle: 20, direction: { angleDeg: -25 } });
  assert.match(off.reason, /Mid-off|Cover/);
  assert.match(leg.reason, /Mid-on|Mid-wicket/);
});
