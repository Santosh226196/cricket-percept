import test from "node:test";
import assert from "node:assert/strict";
import { DETECTABLE_SHOTS, SHOT_CATALOG, rankShots, shotByLabel, shotFamilies } from "../src/lib/shotCatalog.js";
import { SHOT_LABELS, fuseShot, measuredShotType } from "../src/lib/shotFusion.js";
import { SHOT_TYPES, classifyShot, nameShot, shotMix } from "../src/lib/battingCharts.js";

const best = (ev) => rankShots(ev).ranked[0].shot.id;

test("the list is large, unique and maps only to real model classes", () => {
  assert.ok(DETECTABLE_SHOTS.length >= 50);
  assert.equal(new Set(SHOT_CATALOG.map((s) => s.id)).size, SHOT_CATALOG.length);
  assert.equal(new Set(SHOT_CATALOG.map((s) => s.label)).size, SHOT_CATALOG.length);
  SHOT_CATALOG.forEach((s) => assert.ok(s.model === null || SHOT_LABELS.includes(s.model), s.id));
  assert.equal(shotFamilies().flatMap((g) => g.shots).length, SHOT_CATALOG.length);
});

// Written as a coach would describe each ball, not read back from the profiles.
const CASES = [
  ["straight_drive", { angle: 2, launch: 3, exit: 90, carry: 12, contactH: 0.3, foot: "front", lengthM: 3 }],
  ["off_drive", { angle: 20, launch: 2, exit: 85, carry: 10, contactH: 0.3, foot: "front", lengthM: 3 }],
  ["cover_drive", { angle: 47, launch: 2, exit: 90, carry: 10, contactH: 0.35, foot: "front", lengthM: 4 }],
  ["square_drive", { angle: 70, launch: 1, exit: 85, carry: 9, contactH: 0.35, foot: "front", lengthM: 4 }],
  ["on_drive", { angle: -19, launch: 2, exit: 85, carry: 10, contactH: 0.3, foot: "front", lengthM: 3 }],
  ["back_foot_punch", { angle: 42, launch: 2, exit: 80, carry: 12, contactH: 0.9, foot: "back", lengthM: 8 }],
  ["square_cut", { angle: 85, launch: 3, exit: 95, carry: 14, contactH: 0.9, foot: "back", lengthM: 9 }],
  ["late_cut", { angle: 132, launch: -3, exit: 55, carry: 5, contactH: 0.6, foot: "back", lengthM: 8 }],
  ["upper_cut", { angle: 120, launch: 35, exit: 95, carry: 50, contactH: 1.6, foot: "back", lengthM: 11 }],
  ["pull_shot", { angle: -75, launch: 4, exit: 95, carry: 18, contactH: 1.1, foot: "back", lengthM: 9 }],
  ["hook_shot", { angle: -115, launch: 25, exit: 95, carry: 45, contactH: 1.6, foot: "back", lengthM: 12 }],
  ["flick_shot", { angle: -48, launch: 5, exit: 75, carry: 12, contactH: 0.5, foot: "front", lengthM: 4 }],
  ["leg_glance", { angle: -130, launch: 0, exit: 60, carry: 5, contactH: 0.7, lengthM: 6 }],
  ["sweep", { angle: -100, launch: 5, exit: 80, carry: 12, contactH: 0.25, foot: "front", lengthM: 4 }],
  ["reverse_sweep", { angle: 100, launch: 5, exit: 70, carry: 10, contactH: 0.25, foot: "front", lengthM: 4 }],
  ["slog_sweep", { angle: -60, launch: 35, exit: 100, carry: 60, contactH: 0.3, foot: "front", lengthM: 4 }],
  ["lofted_cover_drive", { angle: 46, launch: 32, exit: 100, carry: 60, contactH: 0.4, foot: "front", lengthM: 4 }],
  ["lofted_off_drive", { angle: 20, launch: 32, exit: 100, carry: 60, contactH: 0.4, foot: "front", lengthM: 4 }],
  ["scoop_shot", { angle: -170, launch: 50, exit: 70, carry: 30, contactH: 0.4, foot: "front", lengthM: 3 }],
  ["forward_defence", { angle: 5, launch: -5, exit: 22, carry: 2, contactH: 0.3, foot: "front", lengthM: 5 }],
  ["back_foot_defence", { angle: -8, launch: -5, exit: 22, carry: 2, contactH: 0.9, foot: "back", lengthM: 9 }],
  ["thick_outside_edge", { angle: 78, launch: 35, exit: 44, pace: 45, carry: 13, contactH: 0.85, foot: "back", lengthM: 3, batSlope: 58 }],
  ["drive_on_the_up", { angle: 24, launch: 4, exit: 88, carry: 13, contactH: 0.95, foot: "front", lengthM: 7.6, batSlope: 58 }],
  ["back_foot_loft", { angle: 46, launch: 34, exit: 95, carry: 55, contactH: 1.1, foot: "back", lengthM: 8.5, batSlope: 50 }],
  ["steer", { angle: 138, launch: -2, exit: 42, carry: 4, contactH: 0.8, lengthM: 6, batSlope: 60, pace: 110 }],
  ["short_arm_jab", { angle: -33, launch: 4, exit: 85, carry: 14, contactH: 1.05, foot: "back", lengthM: 8, batSlope: 20 }],
  ["hip_tuck", { angle: -94, launch: 0, exit: 45, carry: 5, contactH: 1.0, foot: "back", lengthM: 9, batSlope: 55 }],
  ["lofted_flick", { angle: -47, launch: 36, exit: 95, carry: 58, contactH: 0.5, foot: "front", lengthM: 4, batSlope: 52 }],
  ["reverse_slog_sweep", { angle: 78, launch: 35, exit: 95, carry: 55, contactH: 0.3, foot: "front", lengthM: 4, batSlope: 15 }],
  ["slice_over_point", { angle: 78, launch: 32, exit: 95, carry: 58, contactH: 0.6, foot: "front", lengthM: 4, batSlope: 52 }],
  ["slog_long_on", { angle: -21, launch: 38, exit: 98, carry: 62, contactH: 0.8, foot: "front", lengthM: 5, batSlope: 18 }],
  ["paddle_scoop", { angle: -139, launch: 45, exit: 70, carry: 32, contactH: 0.4, foot: "front", lengthM: 4 }],
  ["reverse_scoop", { angle: 147, launch: 48, exit: 70, carry: 32, contactH: 0.35, foot: "front", lengthM: 4 }],
  ["yorker_dig", { angle: 6, launch: -8, exit: 40, carry: 3, contactH: 0.08, foot: "front", lengthM: 0.6, batSlope: 62 }],
  ["leading_edge", { angle: 14, launch: 76, exit: 42, carry: 6, contactH: 0.6, lengthM: 5, batSlope: 58 }],
  ["top_edge", { angle: -170, launch: 62, exit: 70, carry: 25, contactH: 1.4, foot: "back", lengthM: 10, batSlope: 12, pace: 110 }],
  ["outside_edge", { angle: 158, launch: 8, exit: 100, carry: 14, contactH: 0.6, foot: "front", lengthM: 6 }],
];
for (const [id, ev] of CASES) test(`names a textbook ${id}`, () => assert.equal(best(ev), id));

// From a real clip: launch read high off a ball that hardly left the bat.
test("a dead ball that popped up is a block, not a lofted drive", () => {
  for (const foot of ["front", "back", null]) {
    assert.match(best({ angle: 24, angleApprox: true, launch: 30, exit: 28, carry: 5, contactH: 0.6, foot }), /defence/);
  }
});

test("a shot is not offered without the measurement that defines it", () => {
  const ids = rankShots({ angle: -100 }).ranked.map((r) => r.shot.id);
  for (const id of ["sweep", "hook_shot", "slog_sweep", "scoop_shot", "forward_defence"]) assert.equal(ids.includes(id), false, id);
  assert.equal(rankShots({ angle: null }), null);
});

test("a ball between two shots shows both and says it is close", () => {
  const d = measuredShotType({ contact: true, angleDeg: 33, angles: { bat: { foot: "Front foot" } } });
  assert.deepEqual([d.label, d.alternatives[0].label].sort(), ["Cover drive", "Off drive"]);
  assert.equal(d.close, true);
});

test("pace of the delivery is never read as exit speed", () => {
  const d = measuredShotType({ side: "both", contact: true, angleDeg: 0, speed: 130, carry: 2, angles: { bat: { foot: "Front foot", launchDeg: 0 } } });
  assert.equal(d.id, "forward_defence");
});

test("the chart slice and the result card always name the same shot", () => {
  for (let a = -180; a <= 180; a += 7) for (const launchDeg of [0, 30]) {
    const ball = { side: "batting", contact: true, angleDeg: a, carry: 30, speed: 85, shot: "x", angles: { bat: { launchDeg, contactHeightM: 0.6 } } };
    const c = classifyShot(ball), d = measuredShotType(ball);
    assert.equal(c?.shot, d?.label);
    if (c) assert.ok(SHOT_TYPES.some((t) => t.key === c.key));
  }
});

test("a shot set by the operator wins everywhere", () => {
  const ball = nameShot({ side: "batting", contact: true, angleDeg: 45, carry: 30, speed: 85, shot: "Cover drive", shotConfirmed: "Switch hit" });
  assert.equal(ball.shot, "Switch hit");
  assert.equal(fuseShot(ball, null).name, "Switch hit");
  assert.equal(shotMix([ball]).rows[0].shots[0].label, "Switch hit");
  assert.equal(shotByLabel("switch hit").model, null);
});

test("only a model trained on the user's clips may change the measured name", () => {
  const ball = { side: "batting", contact: true, angleDeg: -62, carry: 20, speed: 85, angles: { bat: { launchDeg: 4 } } };
  const pull = { probabilities: { "Pull shot": 97, Flick: 3 } };
  const flick = { probabilities: { Flick: 97, "Pull shot": 3 } };
  assert.equal(fuseShot(ball, pull).name, fuseShot(ball, flick).name);
  assert.equal(fuseShot(ball, pull, { modelTrusted: true }).name, "Pull shot");
  assert.equal(fuseShot(ball, flick, { modelTrusted: true }).name, "Flick");
});

test("a held ball is not given a measured shot name", () => {
  const ball = { side: "batting", contact: true, untrusted: true, angleDeg: 180, shot: "Third man", shotRegion: "Third man", directionQuality: { ok: false, approx: true }, angles: { bat: { launchDeg: 50, contactHeightM: 0.4 } } };
  assert.equal(measuredShotType(ball), null);
  assert.equal(nameShot(ball).shot, "Third man");
  assert.equal(nameShot(ball).shotType, null);
});

test("a shaky track spreads its vote instead of sounding certain", () => {
  const ev = { angle: 45, launch: 3, exit: 90, foot: "front", lengthM: 4, contactH: 0.4 };
  const p = (more) => rankShots({ ...ev, ...more }).ranked[0].p;
  assert.ok(p({ angleSd: 20, launchSd: 10 }) < p({ angleSd: 1, launchSd: 1 }) - 0.1);
});

test("the kind of stroke is reported even when two neighbours are close", () => {
  const d = measuredShotType({ contact: true, angleDeg: 33, angles: { bat: { foot: "Front foot", launchDeg: 2 } } });
  assert.ok(d.familyShare > d.confidence + 15, `${d.familyShare} ${d.confidence}`);
});

test("the bat angle survives a lost batter box: the body pose stands in", async () => {
  const { batSlopeAtContact } = await import("../src/lib/clipAnalysis.js");
  const joints = Array(17).fill(null);
  joints[5] = [98, 100]; joints[6] = [106, 100]; joints[11] = [100, 160]; joints[12] = [104, 160];
  const at = { u: 202, v: 200 }, swing = [{ t: 0.5, joints }];
  assert.equal(batSlopeAtContact([], { batterTrack: [], swing }, 0.5, at), 45);
  assert.equal(batSlopeAtContact([], { batterTrack: [], swing }, 0.7, at), null);
  assert.equal(batSlopeAtContact([], { batterTrack: [], swing: [] }, 0.5, at), null);
});

test("a soft ball going almost straight up is a mishit even when the bat was not seen", () => {
  const r = rankShots({ angle: 5, launch: 75, exit: 45, carry: 8, contactH: 0.9, batSlope: null });
  assert.equal(r.ranked[0].shot.id, "skied");
});

test("a waist-high ball hit square with a flat bat is a cut, however full it pitched", () => {
  const ev = { angle: 75, launch: 15, exit: 44, carry: 9, pace: 28, batSlope: 30, batDeg: 71, contactH: 0.9, lengthM: 1.4, foot: null, swing: null, contact: true };
  assert.equal(rankShots(ev).ranked[0].shot.id, "square_cut");
  // The same ball with the bat seen upright is no cut.
  assert.notEqual(rankShots({ ...ev, batSlope: 60, batDeg: 15 }).ranked[0].shot.family, "Cut");
});
