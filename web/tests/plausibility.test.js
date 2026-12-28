import test from "node:test";
import assert from "node:assert/strict";
import { applyPlausibilityGate } from "../src/lib/plausibility.js";

test("withdrawing speed/carry also withdraws the runs derived from them", () => {
  // A short, measured shot can still have a direction, but the carry-derived
  // "four" must not survive beside "carry unavailable". No fabricated dot claim:
  // the run fields are explicitly marked unverified.
  const ball = {
    ok: true,
    // A short measured track is what makes the carry-derived numbers untrusted.
    path: [
      { t: 1.5, x: 0, y: 1, z: 20 },
      { t: 1.55, x: 1, y: 2, z: 19 },
      { t: 1.6, x: 2, y: 3, z: 18 },
      { t: 1.65, x: 3, y: 4, z: 17 },
    ],
    speed: 130,
    carry: 62,
    runs: 4,
    batterRuns: 4,
    dot: false,
    runDetail: { runs: 4, label: "FOUR", reason: "cleared the rope after 62 m" },
    directionQuality: { ok: true, confidence: "High" },
    shotResult: { distance: 62, carryAndRoll: 70, exitKmh: 130 },
    angles: { bat: { launchDeg: 38, carryM: 62 } },
  };
  const warnings = [
    { id: "server-truncated", label: "Short track", detail: "only 4 points" },
  ];
  const out = applyPlausibilityGate(ball, { warnings });
  assert.equal(out.carry, null);
  assert.equal(out.carryUnavailable, true);
  assert.equal(out.shotResult.distance, null);
  assert.equal(out.shotResult.carryAndRoll, null);
  assert.equal(out.shotResult.exitKmh, null);
  assert.equal(out.speed, null);
  // No run evidence means no run claim at all: not even a fabricated dot ball.
  assert.equal(out.runs, null);
  assert.equal(out.batterRuns, null);
  assert.equal(out.dot, null);
  assert.equal(out.runUnverified, true);
  assert.equal(out.runDetail.runs, null);
  assert.equal(out.runDetail.label, "unverified");
  assert.equal(out.runDetail.unverified, true);
  // A held track replaces the reason with the exact hold message, which stays visible.
  assert.match(out.runDetail.reason, /Held:|unverified/);
});

test("the gate is idempotent: a second pass does not re-mutate withdrawn fields", () => {
  const ball = {
    speed: null, carry: null, runs: 0, batterRuns: 0, dot: true,
    runDetail: { runs: 0, label: "unverified", reason: "Run estimate unverified — Track too short", unverified: true },
    speedUnavailableReason: "Track too short for speed/carry",
  };
  const first = applyPlausibilityGate(ball, { warnings: [{ id: "short", detail: "4 points" }] });
  const second = applyPlausibilityGate(first, { warnings: [{ id: "short", detail: "4 points" }] });
  assert.deepEqual(second.runDetail, first.runDetail);
  assert.equal(second.runs, first.runs);
  assert.equal(second.dot, first.dot);
});
