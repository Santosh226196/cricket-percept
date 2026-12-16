import test from "node:test";
import assert from "node:assert/strict";
import { ballPath, launchForTarget, launchFromAngles, launchFromShot, predictRuns, runTime, LEVELS } from "../src/lib/runPredict.js";
import { estimateRuns } from "../src/lib/match.js";
import { freeFlight } from "../src/lib/pitch.js";

const shot = (c, o) => predictRuns(launchFromAngles(c), o);

test("same input, same answer (deterministic)", () => {
  const c = { angleDeg: 37, exitKmh: 88, launchDeg: 6 };
  assert.deepEqual(shot(c), shot(c));
});

test("a big lofted hit is a six, a hard skimming drive is a four", () => {
  assert.equal(shot({ angleDeg: 0, exitKmh: 130, launchDeg: 30 }).runs, 6);
  const four = shot({ angleDeg: 2, exitKmh: 120, launchDeg: 4 });
  assert.equal(four.runs, 4);
  assert.equal(four.rope.phase, "ground");
});

test("a defensive block goes nowhere", () => {
  const p = shot({ angleDeg: 5, exitKmh: 25, launchDeg: 0 });
  assert.equal(p.runs, 0);
  assert.ok(p.total < 8);
});

test("a mistimed loft straight to a fielder is a catch, not runs", () => {
  const p = shot({ angleDeg: -15, exitKmh: 70, launchDeg: 35 }, { fieldKey: "attacking" });
  assert.equal(p.label, "CAUGHT?");
  assert.equal(p.runs, 0);
  assert.equal(p.catchChance.clean, true);
});

test("a push into a gap gives runs, and better fielders give fewer", () => {
  const c = { angleDeg: -80, exitKmh: 70, launchDeg: 3 };
  const street = shot(c, { level: "street", fieldKey: "defensive" });
  const pro = shot(c, { level: "pro", fieldKey: "defensive" });
  assert.ok(street.runs >= 1, street.reason);
  assert.ok(pro.runs <= street.runs);
  assert.ok(street.fielder?.name);
  assert.ok(street.timeline.ballAtStumpsS > street.timeline.collectS);
});

test("the projected path starts at the bat, flies, then rolls", () => {
  const p = shot({ angleDeg: 45, exitKmh: 90, launchDeg: 20 });
  assert.equal(p.path[0].phase, "air");
  assert.equal(p.path.at(-1).phase === "ground" || p.rope != null, true);
  assert.ok(p.carry > 10 && p.carry < p.total + 0.01);
  // +x is the off side: a cover shot goes to +x.
  assert.ok(p.landing.x > 0);
});

test("fielders take longer the further they run", () => {
  const lv = LEVELS.club;
  assert.ok(runTime(0, lv) === lv.reaction);
  assert.ok(runTime(30, lv) > runTime(10, lv));
});

test("calculator: a dragged target is where the ball lands or stops", () => {
  const g = launchForTarget({ angleDeg: 30, distanceM: 40, type: "ground" });
  assert.ok(Math.abs(ballPath(g.launch).total - 40) < 0.5);
  const l = launchForTarget({ angleDeg: 30, distanceM: 40, type: "lofted" });
  assert.ok(Math.abs(ballPath(l.launch).carry - 40) < 0.5);
});

test("a tracked shot's world launch is turned hand-relative", () => {
  const s = { launch: { x: 0, y: 1, z: 1, vx: 10, vy: 3, vz: 15 } };
  assert.ok(launchFromShot(s, "right").vx > 0);
  assert.ok(launchFromShot(s, "left").vx < 0);
});

test("estimateRuns uses the predictor for tracked shots", () => {
  const r = estimateRuns({ launch: { x: 0, y: 1, z: 1, vx: 0, vy: 18, vz: 31 } });
  assert.equal(r.runs, 6);
  assert.ok(r.projection?.path?.length > 5);
});

test("free flight stops at a net, and nets mode keeps only the first half second", () => {
  const dt = 1 / 60;
  const out = Array.from({ length: 12 }, (_, i) => ({ t: i * dt, x: 0, y: 1, z: 1 + 0.4 * i }));
  const back = Array.from({ length: 8 }, (_, i) => ({ t: (12 + i) * dt, x: 0, y: 1, z: 5.4 - 0.5 * (i + 1) }));
  const net = freeFlight([...out, ...back]);
  assert.equal(net.cut, "net");
  assert.equal(net.points.at(-1).z, 5.4);       // nothing after the net is kept
  const nets = Array.from({ length: 60 }, (_, i) => ({ t: i * dt, x: 0, y: 1, z: 1 + 0.3 * i }));
  const kept = freeFlight(nets, { venue: "nets" });
  assert.equal(kept.cut, "time");
  assert.ok(kept.keptS <= 0.5);
});

test("short phone track: runs come from a spread of launches, with the range shown", async () => {
  const { predictFromShot } = await import("../src/lib/runPredict.js");
  const shot = { launch: { x: 0, y: 0.8, z: 1, vx: 8, vy: 4, vz: 18 }, path: Array.from({ length: 6 }, (_, i) => ({ t: i / 30 })) };
  const p = predictFromShot(shot, { hand: "right", ropeM: 65 });
  assert.ok(p && Number.isInteger(p.runs));
  assert.ok(Array.isArray(p.runsRange) && p.runsRange[0] <= p.runs && p.runs <= p.runsRange[1]);
  // A long, well-measured track keeps the single measured answer.
  const long = predictFromShot({ ...shot, path: Array.from({ length: 20 }, (_, i) => ({ t: i / 30 })) }, { hand: "right", ropeM: 65 });
  assert.equal(long.runsRange, undefined);
});

test("noise cannot make an impossible shot: exit speed is capped at 160 km/h", async () => {
  const { predictFromShot } = await import("../src/lib/runPredict.js");
  const p = predictFromShot({ launch: { x: 0, y: 0.8, z: 1, vx: 0, vy: 30, vz: 90 }, path: new Array(20).fill({}) }, { ropeM: 65 });
  assert.ok(p.exitKmh <= 160.5, `exit ${p.exitKmh}`);
});
