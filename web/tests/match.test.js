import test from "node:test";
import assert from "node:assert/strict";
import { broadcastCall, estimateRuns, fielderForAngle, isDot, lastOverAnalysis, matchStats, runsFromShot, wagonWheel } from "../src/lib/match.js";

test("a dot ball is still counted as a delivery", () => {
  const log = [
    { runs: 0, ms: 900, dot: true },
    { runs: 0, ms: 800, dot: true },
    { runs: 4, ms: 1000, dot: false },
  ];
  const s = matchStats(log);
  assert.equal(s.balls, 3);
  assert.equal(s.dots, 2);
  assert.equal(s.runs, 4);
  assert.equal(s.overs, "0.3");
  assert.equal(s.runRate, 8);
  assert.equal(s.avgMs, 900);
});

test("shot results map to runs, and no shot is a dot", () => {
  assert.equal(runsFromShot(null), 0);
  assert.equal(runsFromShot({ label: "SIX" }), 6);
  assert.equal(runsFromShot({ label: "FOUR" }), 4);
  assert.equal(runsFromShot({ label: "SINGLE" }), 1);
  assert.equal(isDot(0), true);
  assert.equal(isDot(1), false);
});

test("over summary includes dots and wickets from a full over", () => {
  const log = [0, 1, 0, 4, 0, -1].map((runs) => ({ runs, ms: 700 }));
  const s = matchStats(log);
  assert.equal(s.overs, "1.0");
  assert.equal(s.runs, 5);
  assert.equal(s.wickets, 1);
  assert.equal(s.dots, 3);
  assert.equal(s.fours, 1);
  assert.equal(s.perOver[0].over, 1);
  assert.equal(s.perOver[0].dots, 3);
  assert.equal(s.perOver[0].wickets, 1);
});

test("an empty match has safe defaults", () => {
  const s = matchStats([]);
  assert.equal(s.overs, "0.0");
  assert.equal(s.runRate, 0);
  assert.equal(s.avgMs, 0);
  assert.deepEqual(s.perOver, []);
});

test("wagon wheel groups runs by shot region", () => {
  const wheel = wagonWheel([
    { shot: "Cover / extra cover", runs: 4 },
    { shot: "Cover / extra cover", runs: 1 },
    { shot: "Fine leg", runs: 2 },
    { shot: "DOT BALL", runs: 0 },
  ]);
  const cover = wheel.find((w) => w.region === "Cover");
  const fine = wheel.find((w) => w.region === "Fine leg");
  assert.equal(cover.balls, 2);
  assert.equal(cover.runs, 5);
  assert.equal(fine.runs, 2);
});

test("last-over analysis summarises swing, speed and wagon wheel", () => {
  const balls = [
    { runs: 0, speed: 130, moveCm: 8, shot: "DOT BALL" },
    { runs: 1, speed: 132, moveCm: 10, shot: "Straight" },
    { runs: 4, speed: 128, moveCm: 12, shot: "Cover / extra cover" },
    { runs: 0, speed: 135, moveCm: 6, shot: "DOT BALL" },
    { runs: 6, speed: 129, moveCm: 9, shot: "Mid-wicket / mid-on" },
    { runs: 2, speed: 131, moveCm: 7, shot: "Square leg" },
  ];
  const o = lastOverAnalysis(balls);
  assert.equal(o.count, 6);
  assert.equal(o.runs, 13);
  assert.equal(o.dots, 2);
  assert.equal(o.avgSpeed, 131);
  assert.equal(o.avgSwingCm, 9);
  assert.equal(o.wheel.length, 9);
});

test("run classification uses carry, exit speed and fielding gaps — not always 1", () => {
  const base = { label: "IN PLAY", distance: 22, carryAndRoll: 24, exitKmh: 95, launchAngle: 25,
    direction: { angleDeg: 45 }, path: [{ x: 14, z: 16 }] };
  assert.equal(runsFromShot(null), 0);
  assert.equal(runsFromShot({ ...base, label: "SIX", distance: 70 }), 6);
  assert.equal(runsFromShot({ ...base, label: "FOUR", carryAndRoll: 68 }), 4);
  assert.equal(runsFromShot({ ...base, distance: 5, exitKmh: 40 }), 0);   // mistimed → dot
  assert.equal(runsFromShot({ ...base, distance: 30 }), 2);               // into a gap
  assert.equal(runsFromShot({ ...base, distance: 60 }), 3);               // deep in the outfield
  assert.equal(estimateRuns({ ...base, distance: 12 }).runs, 1);          // modest hit
});

test("run estimate honours the configured boundary rope", () => {
  const shot = { label: "IN PLAY", distance: 52, carryAndRoll: 56,
    exitKmh: 110, launchAngle: 28, direction: { angleDeg: 35 }, path: [] };
  // 52 m carry + 4 m roll reaches a 55 m rope (four) but not a 75 m rope.
  assert.equal(estimateRuns(shot, { ropeM: 55 }).runs, 4);
  assert.equal(estimateRuns(shot, { ropeM: 75 }).runs, 2);
  assert.equal(runsFromShot({ ...shot, label: "SIX" }, { ropeM: 55 }), 6);
});

test("wagon wheel uses measured angles when present", () => {
  const wheel = wagonWheel([
    { angleDeg: 0, runs: 4, carry: 30, side: "batting" },
    { angleDeg: 45, runs: 6, carry: 70, side: "batting" },
    { angleDeg: -75, runs: 1, carry: 12, side: "batting" },
    { angleDeg: 0, runs: 0, dot: true, side: "batting" },
  ]);
  assert.equal(wheel.find((w) => w.region === "Straight").runs, 4);
  assert.equal(wheel.find((w) => w.region === "Cover").runs, 6);
  assert.equal(wheel.find((w) => w.region === "Square leg").balls, 1);
  assert.ok(wheel.find((w) => w.region === "Straight").shots[0].angleDeg === 0);
});

test("broadcast commentary reads like a scorecard feed", () => {
  const line = broadcastCall({ id: "1", side: "bowling", speed: 138, lengthZone: "Good length",
    line: "Outside off", movement: "Inswinger (into the batter)", runs: 0 });
  assert.match(line, /138 km\/h/);
  assert.match(line, /good length/);
  assert.match(line, /no run/);
  assert.equal(broadcastCall({}), "Awaiting delivery…");
});

test("fielder direction is stable for production zones", () => {
  assert.equal(fielderForAngle(45), "Cover");
  assert.equal(fielderForAngle(-45), "Mid-wicket");
  assert.equal(fielderForAngle(-80), "Square leg");
  assert.equal(fielderForAngle(-20), "Mid-on");
  assert.equal(fielderForAngle(0), "Straight");
  assert.equal(fielderForAngle(80), "Point");
});
