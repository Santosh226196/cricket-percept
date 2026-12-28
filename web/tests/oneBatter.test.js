// The marks on the video and the result must name the same batter.
import test from "node:test";
import assert from "node:assert/strict";
import { oneBatter } from "../src/lib/oneBatter.js";

const REAL = [900, 2200, 1100, 2700], TREE = [40, 1650, 300, 2000], NEAR = [0, 2300, 500, 3800];
const joints = Array.from({ length: 17 }, (_, i) => (i === 3 ? null : [950 + i, 2300 + i]));
const players = { batterTrack: [0.4, 0.5, 0.6, 0.7].map((t) => ({ t, box: REAL })), swing: [{ t: 0.5, joints }] };
const vision = (box, role = "batsman") => ({ roleTracks: { 2: "batsman", 3: "bowler" },
  frames: [0.1, 0.45, 0.5, 0.65, 1.2].map((t) => ({ t, balls: [1], people: [...(box ? [{ role, box, score: 0.3 }] : []), { role: "bowler", box: NEAR, score: 0.9 }] })) });
const batter = (f) => f.people.filter((p) => p.role === "batsman");

test("a tree marked as the batter is replaced by the batter who played the ball, and dropped elsewhere", () => {
  const v = oneBatter(vision(TREE), players);
  assert.deepEqual(v.frames.map((f) => batter(f).length), [0, 1, 1, 1, 0]);
  assert.deepEqual(batter(v.frames[2])[0].box, REAL);
  assert.equal(batter(v.frames[2])[0].keypoints.length, 17);
  assert.deepEqual(batter(v.frames[2])[0].keypoints[3], [0, 0, 0]);
  assert.ok(v.frames.every((f) => f.people.some((p) => p.role === "bowler") && f.balls.length === 1));
});
test("the right batter is left alone, also outside the frames of the analysis", () => {
  const v = vision([905, 2210, 1095, 2705]);
  assert.equal(oneBatter(v, players), v);
});
test("a missing batter is filled in, and a batter called the bowler is not both", () => {
  assert.equal(batter(oneBatter(vision(null), players).frames[1]).length, 1);
  const f = oneBatter(vision(REAL, "bowler"), players).frames[2];
  assert.deepEqual(f.people.map((p) => p.box), [NEAR, REAL]);
});
test("without a sure batter in the result nothing changes", () => {
  const v = vision(TREE);
  assert.equal(oneBatter(v, null), v);
  assert.equal(oneBatter(v, { ...players, batterUnreliable: true }), v);
  assert.equal(oneBatter(null, players), null);
});
