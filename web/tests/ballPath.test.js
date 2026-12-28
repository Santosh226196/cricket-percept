// The engine's measured ball path: camera distance from the lens, contact,
// misses, and shots named from the bat's slope.
import test from "node:test";
import assert from "node:assert/strict";
import { analyseClipTracks, batSlopeAtContact, calibrateFromLens } from "../src/lib/clipAnalysis.js";
import { rankShots } from "../src/lib/shotCatalog.js";
import { broadcastChecks } from "../src/lib/broadcast.js";
import { evaluatePlausibility } from "../src/lib/plausibility.js";
import { fuseShot } from "../src/lib/shotFusion.js";

const W = 2160, H = 3840, F = 3000, CAM_H = 1.6, DIST = 10, Z0 = 11, D = 0.067, FPS = 60;
const lens = { focalPx: F };
const HORIZON = H / 2;                         // level camera
const px = (x, y, z, t) => {
  const zc = Z0 - z;
  return { t, u: W / 2 - (F * x) / zc, v: HORIZON + (F * (CAM_H - y)) / zc, d: (F * D) / zc };
};
const box = [W / 2 + 60, HORIZON + (F * (CAM_H - 1.6)) / DIST, W / 2 + 220, HORIZON + (F * CAM_H) / DIST];

/** 10 m/s from z = 9, bounce at z = 4, bat at z = 1. */
function clip(shot, { landT = null, after = 0.4 } = {}) {
  const tb = 0.5, tc = 0.8, pts = [];
  for (let i = 0; i / FPS <= tc + after; i++) {
    const t = i / FPS;
    let p;
    if (t < tb) p = [0, 2 + ((0.04 - 2 + 4.905 * tb * tb) / tb) * t - 4.905 * t * t, 9 - 10 * t];
    else if (t <= tc || !shot) { const s = t - tb; p = [0, 0.04 + 4 * s - 4.905 * s * s, 4 - 10 * s]; }
    else { const s = t - tc; p = [shot[0] * s, 0.8 + shot[1] * s - 4.905 * s * s, 1 + shot[2] * s]; }
    pts.push(px(...p, t));
  }
  const track = pts.map((p) => ({ t: p.t, box }));
  return { pts, alternatives: [], width: W, height: H, lens,
    players: { detector: "yolo", batter: box, batterTrack: track, ballReachedBatter: true, contact: shot ? { t: tc } : null, missed: !shot },
    ballPath: { bounceT: tb, contactT: shot ? tc : null, landT, missed: !shot } };
}
const opts = { cam: { f: 1068, height: CAM_H, tiltDeg: 5, z0: 24.12, facing: -1 }, cameraEnd: "bowler", lockEnd: true, side: "both", hand: "right" };

test("the lens gives the camera distance, whatever end is assumed", () => {
  const cam = calibrateFromLens(lens, { detector: "yolo", batter: box }, { facing: -1, height: CAM_H, cy: H / 2, z0: 24.12 }, H);
  assert.ok(Math.abs(cam.z0 - Z0) < 0.2, `z0 ${cam.z0}`);
  assert.ok(Math.abs(cam.tiltDeg) < 0.5);
  assert.equal(calibrateFromLens(null, { detector: "yolo", batter: box }, { facing: -1 }, H), null);
});

test("speeds and length are right for a camera 10 m from the batter", () => {
  const r = analyseClipTracks(clip([8, 3, 14]), opts);
  assert.ok(r.ok, r.reason);
  assert.ok(Math.abs(r.ball.pace.kmh - 36) < 5, `pace ${r.ball.pace.kmh}`);
  assert.ok(Math.abs(r.ball.lengthM - 4) < 0.5, `length ${r.ball.lengthM}`);
  assert.ok(Math.abs(r.ball.shotResult.exitKmh - 3.6 * Math.hypot(8, 3, 14)) < 8, `exit ${r.ball.shotResult.exitKmh}`);
  assert.ok(Math.abs(r.ball.angleDeg - 29.7) < 5, `angle ${r.ball.angleDeg}`);
});

test("a hard hit straight back does not cancel the delivery", () => {
  const r = analyseClipTracks(clip([0, 3, 22], { after: 0.35 }), opts);
  assert.ok(r.ok && r.ball.contact);
  assert.ok(Number.isFinite(r.ball.lengthM));
});

test("a play and miss is no contact and gets no shot name, even from the model", () => {
  const r = analyseClipTracks(clip(null, { after: 0.1 }), opts);
  assert.ok(r.ok, r.reason);
  assert.equal(r.ball.contact, false);
  assert.equal(r.ball.missed, true);
  assert.equal(fuseShot(r.ball, { ok: true, label: "Lofted shot", probabilities: { "Lofted shot": 1 } }), null);
});

test("a ball hit into the ground keeps its contact and its side", () => {
  const c = clip([-3, -7, 5], { landT: 0.9 });
  for (const p of c.pts) {
    const s = p.t - 0.9;
    if (s > 0) Object.assign(p, px(-0.3 - 3 * s, Math.max(0.04, 0.05 + 4 * s - 4.905 * s * s), 1.5 + 5 * s, p.t));
  }
  const r = analyseClipTracks(c, opts);
  assert.ok(r.ok && r.ball.contact, r.reason);
  assert.ok(r.ball.angleDeg < -15 && r.ball.angleDeg > -50, `angle ${r.ball.angleDeg}`);
});

test("bat slope is read at contact and only there", () => {
  const players = { batterTrack: [{ t: 1, box: [100, 0, 140, 100] }] };
  assert.equal(batSlopeAtContact([{ t: 1, u: 70, v: 70 }], players, 1), 45);
  assert.equal(batSlopeAtContact([{ t: 1, u: 70, v: 70 }], players, 1.2), null);
  assert.equal(batSlopeAtContact([{ t: 1, u: 70, v: 70 }], {}, 1), null);
});

const top = (ev) => rankShots(ev).ranked[0].shot.id;
test("the bat's slope separates a drive from a cross-bat hit in the same direction", () => {
  const leg = { angle: -31, launch: 0, contactH: 1.1, exit: 60, lengthM: 3 };
  assert.equal(top({ ...leg, batSlope: 26 }), "short_arm_jab");            // in front of square
  assert.equal(top({ ...leg, angle: -62, batSlope: 26 }), "pull_shot");
  assert.ok(["flick_shot", "on_drive"].includes(top({ ...leg, contactH: 0.5, batSlope: 55 })));
  assert.equal(top({ angle: 2, launch: 12, contactH: 1, exit: 67, batSlope: 25 }), "flat_bat_hit");
  assert.equal(top({ angle: 2, launch: 12, contactH: 0.5, exit: 67, batSlope: 55 }), "straight_drive");
});

test("shots that need the bat's slope are not offered without it", () => {
  const ids = rankShots({ angle: 0, launch: 10, exit: 70, contactH: 1 }).ranked.map((r) => r.shot.id);
  for (const id of ["flat_bat_hit", "off_side_slap", "slog_long_on"]) assert.ok(!ids.includes(id));
});

test("Both mode reports the shot's exit speed as well as the delivery's pace", () => {
  const c = clip([3, 4, 12]);
  const both = analyseClipTracks(c, opts).ball, bat = analyseClipTracks(c, { ...opts, side: "batting" }).ball;
  assert.ok(Number.isFinite(both.exitSpeed));
  assert.equal(both.exitSpeed, bat.speed);
  assert.equal(both.angleDeg, bat.angleDeg);
});

test("a slow net ball over a lens-measured distance is not refused; over a guessed one it is", () => {
  const slow = { side: "both", contact: true, speed: 26, pace: { kmh: 26 }, lengthM: 2.7, angleDeg: 0, path: Array.from({ length: 20 }, (_, i) => ({ t: i / 60 })) };
  const pace = (b) => broadcastChecks(b, {}).checks.find((c) => c.id === "pace").level;
  assert.equal(pace({ ...slow, distanceFrom: "lens" }), "ok");
  assert.equal(pace(slow), "error");
  assert.equal(pace({ ...slow, distanceFrom: "lens", speed: 9 }), "error");
});

test("a skied mishit keeps its speed and carry when the distance came from the lens", () => {
  const sky = { side: "both", contact: true, exitSpeed: 29, carry: 6, angles: { bat: { launchDeg: 65, maxHeightM: 3.6 } } };
  assert.equal(evaluatePlausibility({ ...sky, distanceFrom: "lens" }).speedCarryUnavailable, false);
  assert.equal(evaluatePlausibility(sky).speedCarryUnavailable, true);
});

test("a clip that lost its lens details is read as a normal phone camera, and says so", () => {
  const c = clip([8, 3, 14]);
  const known = analyseClipTracks(c, opts).ball, lost = analyseClipTracks({ ...c, lens: null }, opts).ball;
  assert.equal(known.lensAssumed, false);
  assert.equal(lost.lensAssumed, true);
  assert.ok(lost.fallbacks.some((f) => f.id === "lens-assumed"));
  assert.ok(Math.abs(lost.shotResult.exitKmh - known.shotResult.exitKmh) < 6, `${lost.shotResult.exitKmh} / ${known.shotResult.exitKmh}`);
});
