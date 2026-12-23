import test from "node:test";
import assert from "node:assert/strict";
import { broadcastCall, estimateRuns, fielderForAngle, isDot, lastOverAnalysis, matchStats, runsFromShot, wagonWheel } from "../src/lib/match.js";
import { shotReport } from "../src/lib/pitch.js";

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

// A shot leaving the bat at `kmh`, `launch` degrees up, `deg` toward off (+) or leg (-).
function struck(deg, launch, kmh, opts) {
  const a = (deg * Math.PI) / 180, l = (launch * Math.PI) / 180, v = kmh / 3.6;
  const pts = Array.from({ length: 12 }, (_, i) => {
    const t = i / 60;
    return { t, x: Math.sin(a) * Math.cos(l) * v * t, z: 1 + Math.cos(a) * Math.cos(l) * v * t, y: 0.5 + Math.sin(l) * v * t - 4.905 * t * t };
  });
  return estimateRuns(shotReport(pts, { ropeM: opts?.ropeM ?? 65 }), opts);
}

test("runs follow the shot and the fielders, not always 1", () => {
  assert.equal(runsFromShot(null), 0);
  assert.equal(struck(0, -5, 25).runs, 0);                                   // block
  assert.equal(struck(48, 3, 90).runs, 0);                                   // hard, straight at cover
  assert.equal(struck(48, 2, 50).runs, 1);                                   // pushed softly at cover
  assert.equal(struck(-146, 3, 80).runs, 1);                                 // down to deep fine leg
  assert.equal(struck(31, 3, 130).runs, 4);                                  // along the ground through the gap
  assert.equal(struck(0, 38, 125).runs, 6);
});

test("the same shot scores differently against a different field", () => {
  const up = struck(-66, 5, 115, { fieldKey: "attacking" });
  assert.equal(up.runs, 4);
  const p4 = (r) => r.probs.find((x) => x.runs === 4)?.p ?? 0;
  assert.ok(p4(struck(31, 3, 130, { fieldKey: "defensive" })) < p4(struck(31, 3, 130, { fieldKey: "attacking" })));
});

test("a ball in the air to a fielder is a catching chance, never a wicket", () => {
  const r = struck(48, 25, 75);
  assert.equal(r.runs, 0);
  assert.ok(r.catchChance > 0.3 && r.catchChance < 0.9, String(r.catchChance));   // hard chances are sometimes dropped
  assert.match(r.reason, /catching chance/);
});

test("run chances add up, and a weak direction is less certain", () => {
  const r = struck(48, 2, 50);
  assert.ok(Math.abs(r.probs.reduce((s, x) => s + x.p, 0) - 1) < 0.03);
  assert.equal(r.confidence, Math.min(0.95, r.probs[0].p));
  const shot = { distance: 12, exitKmh: 90, launchAngle: 3, direction: { angleDeg: 48 } };
  assert.ok(estimateRuns({ ...shot, directionQuality: { ok: false } }).confidence < estimateRuns({ ...shot, directionQuality: { ok: true } }).confidence);
});

test("unmeasured carry gives unknown runs, not a dot ball", () => {
  const r = estimateRuns({ distance: null, direction: { angleDeg: 40 } });
  assert.equal(r.runs, null);
  assert.equal(r.unverified, true);
});

test("run estimate honours the configured boundary rope", () => {
  assert.equal(struck(0, 38, 105, { ropeM: 55 }).runs, 6);
  assert.notEqual(struck(0, 38, 105, { ropeM: 85 }).runs, 6);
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
