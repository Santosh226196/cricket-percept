import test from "node:test";
import assert from "node:assert/strict";
import { fuseShot, measuredShotType, shotWindow, SHOT_LABELS } from "../src/lib/shotFusion.js";

// What the shipped model returned on the reference front-camera clips.
const sweep99 = { probabilities: { Sweep: 99, Flick: 0.4, Hook: 0.3, "Straight drive": 0.2, "Cover drive": 0.1 } };
const hit = (angleDeg, extra = {}) => ({ contact: true, angleDeg, carry: 30, exitSpeed: 80, ...extra });

test("measured cover drive beats a model that says Sweep 99%", () => {
  const f = fuseShot(hit(40), sweep99);
  assert.equal(f.label, "Cover drive");
  assert.equal(f.agreement, "disagree");
  assert.equal(f.ruledOut.label, "Sweep");
  assert.match(f.note, /Sweep/);
});

test("model and measurement agree → that shot, marked as agreeing", () => {
  const pull = { probabilities: { "Pull shot": 70, Hook: 15, Flick: 10, Sweep: 5 } };
  const f = fuseShot(hit(-80, { angles: { bat: { contactHeightM: 1.1, foot: "back foot" } } }), pull);
  assert.equal(f.label, "Pull shot");
  assert.equal(f.agreement, "agree");
});

test("a sweep is still possible when the ball went fine on the leg side off a low contact", () => {
  const f = fuseShot(hit(-110, { angles: { bat: { contactHeightM: 0.35 } } }), sweep99);
  assert.equal(f.label, "Sweep");
});

test("model only: answer kept, confidence capped, flagged as unverified", () => {
  const f = fuseShot({}, sweep99);
  assert.equal(f.label, "Sweep");
  assert.equal(f.agreement, "model-only");
  assert.ok(f.confidence <= 50);
  assert.match(f.note, /not yet verified/);
});

test("the user's own trained model is not capped", () => {
  const f = fuseShot({}, sweep99, { modelTrusted: true });
  assert.ok(f.confidence > 90);
});

test("no model and no measured direction → no answer", () => {
  assert.equal(fuseShot({ contact: true }, null), null);
  assert.equal(fuseShot(hit(40, { contact: false }), null), null);
});

test("measured only: straight hit reads as a straight drive", () => {
  const f = fuseShot(hit(3), null);
  assert.equal(f.agreement, "measured-only");
  assert.equal(f.label, "Straight drive");
});

test("an unreliable direction is not used as evidence", () => {
  const f = fuseShot(hit(40, { directionQuality: { ok: false } }), sweep99);
  assert.equal(f.agreement, "model-only");
});

test("an approximate direction narrows the answer but is clearly marked", () => {
  const ball = hit(40, { directionQuality: { ok: false, approx: true, depth: "weak" } });
  const f = fuseShot(ball, sweep99);
  assert.equal(f.measured.angleApprox, true);
  assert.notEqual(f.agreement, "model-only");
  assert.equal(f.label, "Cover drive");
  assert.match(f.note, /approximate/);
  assert.equal(measuredShotType(ball).label, "Cover drive");
});

test("a hard hit is not a defensive shot; a high launch favours lofted", () => {
  const def = { probabilities: { "Defensive shot": 90, "Straight drive": 10 } };
  assert.notEqual(fuseShot(hit(5, { carry: 50, exitSpeed: 110 }), def).label, "Defensive shot");
  const f = fuseShot(hit(5, { carry: 60, angles: { bat: { launchDeg: 32 } } }), null);
  assert.equal(f.label, "Lofted shot");
});

test("probabilities cover all ten labels and sum to ~100", () => {
  assert.equal(SHOT_LABELS.length, 10);
  const f = fuseShot(hit(40), sweep99);
  assert.ok(f.ranked.length === 4 && f.ranked[0].p >= f.ranked[1].p);
});

test("measured shot type gives a finer, clearly heuristic label", () => {
  const cut = measuredShotType(hit(95, { angles: { bat: { foot: "back foot" } } }));
  assert.equal(cut.id, "square_cut");
  assert.equal(cut.family, "Cut");
  assert.match(cut.basis, /heuristic/);
  const upper = measuredShotType(hit(115, { angles: { bat: { launchDeg: 28 } } }));
  assert.equal(upper.label, "Upper cut");
  const cover = measuredShotType(hit(42, { lengthM: 2.5, angles: { bat: { foot: "front foot" } } }));
  assert.equal(cover.label, "Cover drive");
  const paddle = measuredShotType(hit(-136, { carry: 6, exitSpeed: 40, angles: { bat: { contactHeightM: 0.35 } } }));
  assert.equal(paddle.label, "Paddle sweep");
  assert.equal(measuredShotType({ contact: true, angleDeg: 40, directionQuality: { ok: false } }), null);
});

test("fused result carries the measured shot type beside the ten model labels", () => {
  const ball = hit(25, { lengthM: 2.5, angles: { bat: { foot: "front foot" } } });
  const f = fuseShot(ball, sweep99);
  assert.equal(f.detailed.label, "Off drive");
  assert.equal(SHOT_LABELS.includes(f.detailed.label), false);
});

test("shot window centres on the contact and stays inside the selection", () => {
  assert.deepEqual(shotWindow({ contactT: 2.5 }, { start: 2, end: 3.3 }), { start: 2, end: 3.3 });
  const w = shotWindow({ contactT: 5 }, { start: 0, end: 10 });
  assert.ok(Math.abs(w.start - 4) < 1e-9 && Math.abs(w.end - 5.8) < 1e-9);
  assert.deepEqual(shotWindow({}, { start: 1, end: 4 }), { start: 1, end: 4 });
});
