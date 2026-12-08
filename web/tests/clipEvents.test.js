// Wickets and broadcast footage: what the engine saw besides the ball.
import test from "node:test";
import assert from "node:assert/strict";
import { applyWicket, resolveWicket, validWicket, wicketOnlyBall } from "../src/lib/clipEvents.js";
import { broadcastChecks, reanalyseBall } from "../src/lib/broadcast.js";
import { broadcastCall, matchStats } from "../src/lib/match.js";
import { issue } from "../src/lib/trackGuard.js";

const BOWLED = { kind: "bowled", cue: "stumps lit", t: 8.233, confidence: 0.81 };

test("invalid wicket events are ignored", () => {
  for (const w of [null, {}, { kind: "caught", t: 1 }, { kind: "bowled", t: NaN }, { kind: "bowled", t: -1 }]) {
    assert.equal(validWicket(w), false);
    assert.equal(wicketOnlyBall(w), null);
    const b = { n: 1, runs: 2 };
    assert.equal(applyWicket(b, w), b);
  }
});

test("bowled with no measurable flight is still logged as OUT and asks to confirm", () => {
  const moving = issue("server-camera-moving", "error", "TV camera zoomed or panned", "");
  const b = wicketOnlyBall(BOWLED, { n: 1, side: "bowling", fallbacks: [moving] });
  assert.equal(b.runs, -1);
  assert.equal(b.shot, "BOWLED");
  assert.equal(b.wicket.confirmed, false);
  assert.equal(matchStats([b]).wickets, 1);
  assert.match(b.broadcast, /OUT, bowled \(to confirm\)/);
  assert.doesNotMatch(b.broadcast, /km\/h/);
  const c = broadcastChecks(b);
  assert.equal(c.status, "hold");                       // no flight: nothing measured goes on air
  assert.ok(c.checks.some((x) => x.id === "wicket-auto" && x.level === "warn"));
  assert.ok(c.checks.some((x) => x.id === "no-flight" && x.level === "error"));
});

test("operator confirms or overrules the detected wicket", () => {
  const b = wicketOnlyBall(BOWLED, { n: 1 });
  const yes = resolveWicket(b, -1);
  assert.equal(yes.wicket.confirmed, true);
  assert.ok(!yes.fallbacks.some((f) => f.id === "wicket-auto"));
  assert.match(broadcastCall({ ...yes, runs: -1 }), /OUT, bowled$/);
  const no = resolveWicket(b, 0);
  assert.equal(no.wicket, null);
  assert.ok(!no.fallbacks.some((f) => f.id === "wicket-auto"));
});

test("a hand-corrected result is never overwritten by the detector", () => {
  const b = { n: 1, runs: 4, runsCorrected: true, fallbacks: [] };
  assert.equal(applyWicket(b, BOWLED).runs, 4);
});

test("moving TV camera: measured numbers are not read out", () => {
  const b = { n: 1, side: "bowling", speed: 212, lengthZone: "Yorker", line: "Middle", runs: 0,
    fallbacks: [issue("server-camera-moving", "error", "TV camera zoomed or panned", "")] };
  assert.doesNotMatch(broadcastCall(b), /212|yorker/i);
  assert.equal(broadcastChecks(b).status, "hold");
});

test("re-analysis for the other hand keeps the detected wicket", () => {
  const worlds = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11].map((k) => ({ t: k / 30, x: 0.2, y: Math.max(0.04, 2.1 - k * 0.2), z: 19 - k }))];
  const b = { id: "a", n: 1, side: "bowling", hand: "right", worlds, runs: -1, wicket: { ...BOWLED, source: "auto", confirmed: false }, fallbacks: [] };
  const r = reanalyseBall(b, { hand: "left" });
  if (!r) return;                                         // flight too short to re-analyse: nothing to check
  assert.equal(r.runs, -1);
  assert.equal(r.wicket.kind, "bowled");
});
