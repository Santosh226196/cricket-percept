import test from "node:test";
import assert from "node:assert/strict";
import { calibrateFromStumps, creaseAt, pitchCalibration } from "../src/lib/crease.js";
import { deliveryRead } from "../src/lib/clipAnalysis.js";
import { BALL_D, toWorld } from "../src/lib/cricketMath.js";

const camera = { f: 3000, height: 1.55, tiltDeg: 4, farM: 14, nearM: 3, across: 0.2, slant: 0.01, farSdM: 0.4 };
const camC = { f: 1000, cx: 540, cy: 960, facing: -1 };

test("a crease always has a status, a confidence and evidence", () => {
  const none = creaseAt(null, "bowler");
  assert.equal(none.status, "unavailable"); assert.equal(none.confidence, 0); assert.ok(none.evidence.length);
  const c = creaseAt({ striker: { status: "reconstructed", confidence: 0.7, coverage: 0.4, line: [[0, 1], [2, 1]], evidence: ["seen"] } });
  assert.equal(c.label, "Reconstructed"); assert.equal(c.confidence, 0.7); assert.ok(c.line);
  assert.equal(creaseAt({ striker: { status: "guess", confidence: 1 } }).status, "unavailable");
});
test("the stumps set the camera, unless the batter's size disagrees", () => {
  const tall = (3000 * 1.6) / 13, ok = calibrateFromStumps({ camera }, { batter: [0, 100, 80, 100 + tall] }, camC, 1920);
  assert.equal(ok.z0, 14); assert.equal(ok.across, 0.2); assert.equal(ok.from, "stumps");
  assert.equal(calibrateFromStumps({ camera }, { batter: [0, 100, 80, 100 + tall * 2] }, camC, 1920), null);
  assert.equal(calibrateFromStumps({ camera }, null, { ...camC, facing: 1 }, 1920), null);
  assert.equal(calibrateFromStumps(null, null, camC, 1920), null);
});
test("sideways distance is read from the stumps, not the middle of the picture", () => {
  const cam = { ...camC, f: 3000, height: 1.55, tiltDeg: 0, z0: 14, across: 0.2, slant: 0 };
  const at = (u) => toWorld({ t: 0, u, v: 960, d: (3000 * BALL_D) / 14 }, cam);
  assert.ok(Math.abs(at(540 + (0.2 * 3000) / 14).x) < 1e-6);
  assert.ok(Math.abs(Math.abs(at(540).x) - 0.2) < 1e-6);
});
test("the calibration says what it was measured from", () => {
  assert.match(pitchCalibration({ camera }).label, /both sets/);
  assert.equal(pitchCalibration({ camera: { ...camera, byBatter: true } }).source, "batter");
  assert.equal(pitchCalibration({}), null);
});
test("the delivery read counts only the ball before contact", () => {
  const pts = Array.from({ length: 30 }, (_, i) => ({ t: i / 30 }));
  assert.deepEqual(deliveryRead(pts, { contactT: 0.5 }), { bounced: false, reached: true, seenS: 0.5 });
  assert.equal(deliveryRead(pts, { bounceT: 0.3, contactT: 0.5 }).bounced, true);
});
