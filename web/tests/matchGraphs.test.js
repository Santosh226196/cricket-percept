import test from "node:test";
import assert from "node:assert/strict";
import { groundOrAir, innings, inningsSummary, lengthLine, manhattan, paceSeries, rateSeries, scoringAreas, scoringSplit, shotTable } from "../src/lib/matchGraphs.js";
import { matchStats } from "../src/lib/match.js";

const hit = (runs, angleDeg, more = {}) => ({ side: "both", contact: true, runs, angleDeg, shot: "x", speed: 110, lengthM: 5, bounce: { xr: 0.3, z: 5 }, angles: { bat: { launchDeg: 0 } }, carry: 5, ...more });
const over1 = [hit(4, 40), hit(0, 5), { runs: 1, extraType: "Wide", extras: 1, legalBall: false, side: "both" }, hit(1, -50), { runs: -1, wicket: { kind: "bowled" }, contact: false, side: "both" }, hit(6, 0), hit(2, 80)];
const log = [...over1, hit(1, 20), hit(0, 20)].map((d, i) => ({ ...d, id: i }));

test("the graphs agree with the scoreboard", () => {
  const s = matchStats(log), rows = innings(log);
  assert.equal(rows.at(-1).total, s.runs);
  assert.equal(rows.at(-1).wickets, s.wickets);
  assert.equal(manhattan(log).reduce((a, o) => a + o.runs, 0), s.runs);
  assert.equal(inningsSummary(log).legal, s.balls);
});

test("Manhattan: a wide adds to its over without using a ball, boundaries kept apart", () => {
  const [a, b] = manhattan(log);
  assert.deepEqual([a.runs, a.boundary, a.other, a.wickets, a.complete], [14, 10, 4, 1, true]);
  assert.deepEqual([b.runs, b.complete], [1, false]);
});

test("a chase shows what is needed, and nothing without a target", () => {
  const s = inningsSummary(log, { target: 30, totalOvers: 5 });
  assert.equal(s.need, 15);
  assert.equal(s.ballsLeft, 22);
  assert.equal(s.required, 4.1);
  assert.equal(inningsSummary(log).required, null);
  assert.ok(rateSeries(log, { target: 30, totalOvers: 5 }).every((r) => r.required > 0));
  assert.ok(rateSeries(log).every((r) => r.required === null));
  assert.equal(inningsSummary([]), null);
});

test("every ball is counted once in the scoring split", () => {
  const { rows, total } = scoringSplit(log);
  assert.equal(total, log.length);
  assert.equal(rows.reduce((a, r) => a + r.runs, 0), matchStats(log).runs);
});

test("extras are not credited to a shot or an area", () => {
  const { areas, total } = scoringAreas(log);
  assert.equal(total, 14);
  assert.equal(areas.reduce((a, z) => a + z.runs, 0), total);
  assert.equal(shotTable(log).reduce((a, s) => a + s.runs, 0), 14);
});

test("a ball without a measured direction or bounce is left out, not placed", () => {
  const blind = [{ id: 1, side: "both", contact: true, runs: 1, shot: "Shot" }];
  assert.equal(scoringAreas(blind).unplaced, 1);
  assert.equal(scoringAreas(blind).total, 0);
  assert.equal(lengthLine(blind).total, 0);
  assert.equal(groundOrAir(blind).total, 0);
  assert.equal(paceSeries(blind).avg, null);
});

test("lengths, heights and pace add up", () => {
  const ll = lengthLine(log);
  assert.equal(ll.rows.flatMap((r) => r.cells).reduce((a, c) => a + c.balls, 0), ll.total);
  assert.equal(groundOrAir(log).rows[0].balls, 7);
  assert.deepEqual([paceSeries(log).avg, paceSeries(log).max], [110, 110]);
});

test("innings measurements count only the balls that were read", async () => {
  const { matchFigures, appealCounts } = await import("../src/lib/matchGraphs.js");
  const rows = matchFigures([{ id: 1, pace: { kmh: 100 }, batSpeed: { kmh: 60 } }, { id: 2, pace: { kmh: 120 }, batSpeed: { kmh: null } }, { id: 3 }]);
  const get = (l) => rows.find((r) => r.label === l);
  assert.equal(get("Ball speed").avg, "110 km/h"); assert.equal(get("Ball speed").highBall, "2");
  assert.equal(get("Bat speed").balls, 1); assert.equal(get("Carry").balls, 0);
  assert.deepEqual(appealCounts([{}, {}], () => ({ calls: [{ label: "Wide", tone: "warn", verdict: "Close" }, { label: "LBW", tone: "ok", verdict: "Not out" }] })), [{ label: "Wide", clear: 0, close: 2 }]);
});
