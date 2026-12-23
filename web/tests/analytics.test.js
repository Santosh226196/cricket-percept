import test from "node:test";
import assert from "node:assert/strict";
import { batterProfile, tacticalAnalysis } from "../src/lib/analytics.js";

const ball = (runs, angleDeg, extra = {}) => ({
  id: String(Math.random()), runs, angleDeg, legalBall: true, ...extra,
});

const over = [
  ball(0, 0), ball(1, 30), ball(4, 45), ball(0, 90), ball(6, -12), ball(2, -60),
];

test("empty match has safe analytics defaults", () => {
  const a = tacticalAnalysis([]);
  assert.equal(a.profile.runs, 0);
  assert.equal(a.profile.balls, 0);
  assert.equal(a.projections.length, 3);
  assert.ok(a.insights.length);
  assert.match(a.headline, /Waiting/);
});

test("batter profile counts runs, dots and boundaries", () => {
  const p = batterProfile(over);
  assert.equal(p.balls, 6);
  assert.equal(p.runs, 13);
  assert.equal(p.dots, 2);
  assert.equal(p.fours, 1);
  assert.equal(p.sixes, 1);
  assert.equal(Math.round(p.strikeRate), 217);
  assert.equal(p.controlPct, 67);
});

test("illegal deliveries are excluded from the profile", () => {
  const p = batterProfile([...over, { runs: 5, legalBall: false }]);
  assert.equal(p.balls, 6);
  assert.equal(p.runs, 13);
});

test("analytics names a strong and a weak scoring zone", () => {
  const a = tacticalAnalysis(over);
  assert.ok(a.profile.strong);
  assert.ok(a.profile.weak);
  assert.ok(a.bowlingPlan.length >= 2);
  assert.ok(a.bowlingCombos.length >= 2);
  assert.ok(a.battingPlan.length >= 2);
  assert.match(a.fieldPlan, /Protect/);
});

test("one ball or one zone gives no plan against the batter", () => {
  assert.equal(tacticalAnalysis(over.slice(0, 5)).ballsNeeded, 1);
  assert.equal(tacticalAnalysis(over).ballsNeeded, 0);
  const same = tacticalAnalysis(Array.from({ length: 6 }, () => ball(1, 0)));
  assert.equal(same.profile.weak, null);
  assert.doesNotMatch([...same.bowlingPlan, same.fieldPlan].join(" "), /null|undefined/);
});

test("projections stay inside realistic bounds", () => {
  const a = tacticalAnalysis(over);
  const risk = a.projections.find((p) => p.key === "risk");
  const runs = a.projections.find((p) => p.key === "runs");
  assert.ok(risk.value >= 0 && risk.value <= 100);
  assert.ok(runs.value >= 0);
  assert.ok(a.projections.every((p) => Number.isFinite(p.value)));
});
