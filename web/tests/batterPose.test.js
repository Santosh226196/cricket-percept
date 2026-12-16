import test from "node:test";
import assert from "node:assert/strict";
import { L, pickBatter, stanceFromFrames, techniqueFromFrames, summariseBatter, torso, personBox, seenPct, findBat } from "../src/lib/batterPose.js";

// A standing person in normalised image units: centre (cx, cy), height h.
// leftNear: the person's left side is nearer the camera (z smaller).
function person(cx, cy, h, { leftNear = true, frontY = 0, wristUp = 0, noseX = 0 } = {}) {
  const lm = Array.from({ length: 33 }, () => ({ x: cx, y: cy, z: 0, visibility: 0.9 }));
  const set = (i, dx, dy, z = 0) => { lm[i] = { x: cx + dx * h, y: cy + dy * h, z, visibility: 0.9 }; };
  const zl = leftNear ? -0.08 : 0.08;
  set(L.nose, noseX, -0.45);
  set(L.lShoulder, -0.06, -0.3, zl); set(L.rShoulder, 0.06, -0.3, -zl);
  set(L.lHip, -0.05, 0, zl); set(L.rHip, 0.05, 0, -zl);
  set(L.lWrist, -0.02, -0.1 - wristUp); set(L.rWrist, 0.02, -0.1 - wristUp);
  set(L.lKnee, -0.05, 0.25); set(L.rKnee, 0.05, 0.25);
  set(L.lAnkle, -0.05, 0.5 + frontY); set(L.rAnkle, 0.05, 0.5);
  return lm;
}

test("the batter is the person nearest the contact point, not the umpire", () => {
  const umpire = person(0.2, 0.5, 0.5), batter = person(0.6, 0.5, 0.3);
  assert.equal(pickBatter([umpire, batter], { x: 0.62, y: 0.55 }), 1);
  assert.equal(pickBatter([umpire, batter], { x: 0.95, y: 0.05 }), -1, "nobody near the ball: not found");
  assert.equal(pickBatter([umpire, batter]), 0, "no hint: the biggest body");
});

test("stance: left side to a camera behind the bowler is a right-hander, and mirrors behind the batter", () => {
  const frames = [0, 1, 2, 3].map((t) => ({ t, landmarks: person(0.5, 0.5, 0.4, { leftNear: true }) }));
  assert.equal(stanceFromFrames(frames, { cameraEnd: "bowler" }).hand, "right");
  assert.equal(stanceFromFrames(frames, { cameraEnd: "batter" }).hand, "left");
  const lh = [0, 1, 2, 3].map((t) => ({ t, landmarks: person(0.5, 0.5, 0.4, { leftNear: false }) }));
  assert.equal(stanceFromFrames(lh, { cameraEnd: "bowler" }).hand, "left");
});

test("stance is not guessed from too few or disagreeing frames", () => {
  assert.equal(stanceFromFrames([{ landmarks: person(0.5, 0.5, 0.4) }]).hand, null);
  const mixed = [true, false, true, false].map((leftNear) => ({ landmarks: person(0.5, 0.5, 0.4, { leftNear }) }));
  assert.equal(stanceFromFrames(mixed).hand, null);
});

test("footwork: a stride toward the camera behind the bowler is front foot", () => {
  const frames = [0, 0.05, 0.1, 0.15].map((s, i) => ({ t: i / 10, landmarks: person(0.5, 0.5, 0.4, { frontY: s }) }));
  const t = techniqueFromFrames(frames, { contactT: 1, hand: "right", cameraEnd: "bowler" });
  assert.equal(t.footwork.kind, "front foot");
  const back = [0, -0.05, -0.1, -0.15].map((s, i) => ({ t: i / 10, landmarks: person(0.5, 0.5, 0.4, { frontY: s }) }));
  assert.equal(techniqueFromFrames(back, { contactT: 1, hand: "right" }).footwork.kind, "back foot");
});

test("backlift and head are read in torso lengths", () => {
  const frames = [0, 0.1, 0.35, 0.1].map((w, i) => ({ t: i / 10, landmarks: person(0.5, 0.5, 0.4, { wristUp: w }) }));
  const t = techniqueFromFrames(frames, { contactT: 1 });
  assert.equal(t.backlift.level, "high");
  assert.equal(t.head.overFrontFoot, true);
  assert.ok(torso(frames[0].landmarks) > 0);
});

test("summary says how many frames the batter was seen in", () => {
  const frames = [{ t: 0, landmarks: null }, ...[1, 2, 3].map((t) => ({ t: t / 10, landmarks: person(0.5, 0.5, 0.4) }))];
  const s = summariseBatter(frames, { contactT: 1 });
  assert.equal(s.framesSeen, 3); assert.equal(s.framesTried, 4); assert.equal(s.stance.hand, "right");
  assert.equal(summariseBatter([{ t: 0, landmarks: null }]), null);
});

/** A grey picture (RGBA like ImageData) with an optional light bar drawn from (x0,y0) at `deg`. */
function picture(w, h, bar) {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) { data[4 * i] = 70; data[4 * i + 1] = 80; data[4 * i + 2] = 60; data[4 * i + 3] = 255; }
  if (bar) {
    const r = (bar.deg * Math.PI) / 180;
    for (let s = 0; s < bar.len; s += 0.5) for (let o = -bar.half; o <= bar.half; o += 0.5) {
      const x = Math.round(bar.x0 + Math.cos(r) * s - Math.sin(r) * o), y = Math.round(bar.y0 + Math.sin(r) * s + Math.cos(r) * o);
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const k = 4 * (y * w + x); data[k] = 215; data[k + 1] = 190; data[k + 2] = 140;
    }
  }
  return { width: w, height: h, data };
}

test("the batter box holds the whole body, with a confidence from how clearly it was seen", () => {
  const lm = person(0.5, 0.5, 0.6);
  const b = personBox(lm, 400, 400);
  for (const i of [L.nose, L.lAnkle, L.rAnkle, L.lWrist]) {
    assert.ok(lm[i].x * 400 >= b.x && lm[i].x * 400 <= b.x + b.w && lm[i].y * 400 >= b.y && lm[i].y * 400 <= b.y + b.h);
  }
  assert.ok(b.y < lm[L.nose].y * 400 - 10, "room for the head above the nose");
  assert.equal(seenPct(lm), 90);
});

test("the bat is found as the light line leaving the hands, and not invented on a plain picture", () => {
  const lm = person(0.5, 0.5, 0.6);
  const gx = 200, gy = (0.5 - 0.1 * 0.6) * 400;                   // between the wrists
  const bat = findBat(picture(400, 400, { x0: gx, y0: gy, deg: 120, len: 110, half: 4 }), lm);
  assert.ok(bat, "bat found");
  assert.ok(Math.abs(bat.angleDeg - 120) <= 8, `bat at ${bat.angleDeg}°`);
  assert.ok(bat.box.x < gx && bat.box.y + bat.box.h > gy + 60, "box runs down and left from the grip");
  assert.equal(findBat(picture(400, 400, null), lm), null);
});
