import test from "node:test";
import assert from "node:assert/strict";
import { interpolateVision, nearestVisionFrame, motionTrail, batTip } from "../src/lib/visionOverlay.js";

test("nearestVisionFrame picks the closest sampled pose frame to video time", () => {
  const frames = [
    { t: 0, people: [] },
    { t: 0.48, people: [] },
    { t: 0.96, people: [] },
  ];
  assert.equal(nearestVisionFrame(frames, 0.1), frames[0]);
  assert.equal(nearestVisionFrame(frames, 0.42), frames[1]);
  assert.equal(nearestVisionFrame(frames, 1.5), frames[2]);
});

test("nearestVisionFrame ignores empty or invalid input", () => {
  assert.equal(nearestVisionFrame(null, 0), null);
  assert.equal(nearestVisionFrame([], 0), null);
  assert.equal(nearestVisionFrame([{ t: "bad" }], 0), null);
  assert.equal(nearestVisionFrame([{ t: 1 }], undefined), null);
});

test("interpolateVision smoothly moves boxes and ball between sampled frames", () => {
  const vision = {
    width: 100, height: 100,
    frames: [
      { t: 0, people: [{ trackId: 1, role: "batsman", box: [0, 0, 10, 20], keypoints: [[0, 0, 1]] }], balls: [{ u: 10, v: 20, d: 8 }], bats: [{ box: [0, 0, 4, 8] }] },
      { t: 0.2, people: [{ trackId: 1, role: "batsman", box: [20, 20, 30, 40], keypoints: [[10, 10, 1]] }], balls: [{ u: 30, v: 40, d: 12 }], bats: [{ box: [10, 10, 14, 18] }] },
    ],
  };
  const frame = interpolateVision(vision, 0.05);
  assert.deepEqual(frame.people[0].box, [5, 5, 15, 25]);
  assert.deepEqual(frame.people[0].keypoints[0], [2.5, 2.5, 1]);
  assert.equal(frame.balls[0].u, 15);
  assert.equal(frame.balls[0].v, 25);
  assert.equal(frame.balls[0].d, 9);
  assert.deepEqual(frame.bats[0].box, [2.5, 2.5, 6.5, 10.5]);
});

test("interpolateVision returns the exact sampled frame at its bounds", () => {
  const vision = { frames: [{ t: 2, balls: [{ u: 1 }] }, { t: 4, balls: [{ u: 2 }] }] };
  assert.equal(interpolateVision(vision, 2).balls[0].u, 1);
  assert.equal(interpolateVision(vision, 4).balls[0].u, 2);
  assert.equal(interpolateVision(null, 1), null);
});

test("interpolateVision does not show an object outside its sightings", () => {
  const vision = { frames: [{ t: 2, balls: [{ u: 1 }] }, { t: 4, balls: [{ u: 2 }] }] };
  assert.deepEqual(interpolateVision(vision, 0).balls, []);
  assert.deepEqual(interpolateVision(vision, 9).balls, []);
});

test("interpolateVision uses neighbouring samples and never overshoots", () => {
  const person = (x) => ({ trackId: 1, role: "batsman", box: [x, 0, x + 10, 10], keypoints: [] });
  const vision = {
    frames: [
      { t: 0, people: [person(0)], balls: [{ u: 0, v: 0, d: 10, conf: 0.5 }] },
      { t: 0.1, people: [person(100)], balls: [{ u: 100, v: 0, d: 10, conf: 0.5 }] },
      { t: 0.2, people: [person(100)], balls: [{ u: 100, v: 0, d: 10, conf: 0.5 }] },
    ],
  };
  assert.equal(interpolateVision(vision, 0.1).people[0].box[0], 100);
  const early = interpolateVision(vision, 0.025);
  assert.ok(early.people[0].box[0] >= 0 && early.people[0].box[0] <= 100);
  assert.ok(early.balls[0].u >= 0 && early.balls[0].u <= 100);
  const late = interpolateVision(vision, 0.15);
  assert.equal(late.people[0].box[0], 100);
  assert.equal(late.balls[0].u, 100);
});

test("interpolateVision never glides across a long sample gap", () => {
  // Preview samples 2.5 s apart: a box halfway between would float over
  // nothing in the picture. Show a sample only near its own time.
  const p = (x) => ({ trackId: 1, role: "batsman", box: [x, 0, x + 10, 10], keypoints: [] });
  const vision = { frames: [{ t: 0, people: [p(0)] }, { t: 2.5, people: [p(500)] }] };
  assert.deepEqual(interpolateVision(vision, 1.25).people, []);
  assert.equal(interpolateVision(vision, 0.05).people[0].box[0], 0);
  assert.equal(interpolateVision(vision, 2.45).people[0].box[0], 500);
});

test("motionTrail returns the ball flow up to now and breaks at gaps", () => {
  const f = (t, u) => ({ t, balls: [{ u, v: 10 }], bats: [] });
  const vision = { frames: [f(0, 0), f(0.05, 5), f(0.1, 10), f(0.9, 90), f(0.95, 95), f(1.0, 100)] };
  const trail = motionTrail(vision, 0.1, "ball");
  assert.equal(trail.length, 1);
  assert.deepEqual(trail[0].map((p) => p.u), [0, 5, 10]);
  assert.deepEqual(motionTrail(vision, 1.0, "ball", { windowS: 2 }).map((s) => s.length), [3, 3]);
});

test("batTip is the bat corner farthest from the batsman's wrists", () => {
  const kp = Array.from({ length: 17 }, () => [0, 0, 0]);
  kp[9] = [10, 10, 0.9]; kp[10] = [12, 12, 0.9];
  const tip = batTip([10, 10, 30, 60], [{ role: "batsman", keypoints: kp }]);
  assert.deepEqual(tip, { u: 30, v: 60 });
});
