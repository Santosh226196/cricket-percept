import test from "node:test";
import assert from "node:assert/strict";
import { mergePoseSwingResult, poseSwingPoint } from "../src/lib/poseLandmarker.js";

const makePose = (offset = 0) => {
  const landmarks = Array.from({ length: 33 }, () => ({ x: 0.5 + offset, y: 0.5, visibility: 1, presence: 1 }));
  const set = (index, x, y, visibility = 1) => { landmarks[index] = { x: x / 300 + offset, y: y / 500, visibility, presence: visibility }; };
  // Body bounds identify the pose that belongs to the batter.
  for (const [i, x, y] of [[11, 140, 120], [12, 160, 120], [23, 140, 260], [24, 160, 260],
    [25, 140, 330], [26, 160, 330], [27, 140, 400], [28, 160, 400], [29, 140, 400], [30, 160, 400], [31, 140, 400], [32, 160, 400]]) set(i, x, y);
  set(13, 130, 200); set(15, 140, 200);
  set(14, 150, 200); set(16, 160, 200);
  return landmarks;
};

test("MediaPipe wrists and elbows yield the existing pixel-space bat swing point", () => {
  const swing = poseSwingPoint({ landmarks: [makePose()] }, {
    batter: [100, 100, 200, 420], width: 300, height: 500, t: 1.25,
  });
  assert.equal(swing.src, "pose");
  assert.equal(swing.t, 1.25);
  assert.equal(swing.u, 236);
  assert.equal(swing.v, 200);
  assert.deepEqual(swing.hands, [150, 200]);
});

test("selects the pose matching the service batter box instead of a distant person", () => {
  const swing = poseSwingPoint({ landmarks: [makePose(-0.3), makePose()] }, {
    batter: [100, 100, 200, 420], width: 300, height: 500, t: 0.5,
  });
  assert.ok(swing);
  assert.equal(swing.u, 236);
});

test("wrist-to-elbow direction is measured in pixels for non-square video", () => {
  const landmarks = makePose();
  const set = (index, x, y) => { landmarks[index] = { x: x / 300, y: y / 500, visibility: 1, presence: 1 }; };
  set(13, 130, 180); set(15, 140, 200);
  set(14, 150, 180); set(16, 160, 200);
  const swing = poseSwingPoint({ landmarks: [landmarks] }, {
    batter: [100, 100, 200, 420], width: 300, height: 500, t: 0.5,
  });
  assert.ok(Math.abs(swing.u - (150 + 86 / Math.sqrt(5))) < 1e-8);
  assert.ok(Math.abs(swing.v - (200 + 172 / Math.sqrt(5))) < 1e-8);
});

test("missing or low-confidence wrist landmarks do not fabricate a swing", () => {
  const landmarks = makePose();
  landmarks[15].visibility = 0.1;
  landmarks[15].presence = 0.1;
  landmarks[16].visibility = 0.1;
  landmarks[16].presence = 0.1;
  assert.equal(poseSwingPoint({ landmarks: [landmarks] }, {
    batter: [100, 100, 200, 420], width: 300, height: 500, t: 0.5,
  }), null);
  assert.equal(poseSwingPoint({ landmarks: [] }, {
    batter: [100, 100, 200, 420], width: 300, height: 500, t: 0.5,
  }), null);
});

test("pose fallback augments held swing-only results without validating the ball", () => {
  const partial = {
    ok: false,
    partialSwingOnly: true,
    players: { swing: [{ t: 0.6, u: 120, v: 200, src: "motion" }] },
  };
  const merged = mergePoseSwingResult(partial, {
    swing: [
      { t: 0.58, u: 124, v: 204, src: "pose" },
      { t: 0.6, u: 126, v: 205, src: "pose" },
      { t: 0.62, u: 130, v: 207, src: "pose" },
    ],
    landmarkCount: 33,
    detectedFrames: 3,
  });
  assert.equal(merged.partialSwingOnly, true);
  assert.equal(merged.ok, false);
  assert.deepEqual(merged.players.swing.map((point) => point.src), ["pose", "pose", "pose"]);
  assert.equal(merged.players.pose.engine, "MediaPipe Pose Landmarker Lite");
});

test("too few pose samples leave held results unchanged", () => {
  const partial = { partialSwingOnly: true, players: { swing: [] } };
  assert.equal(mergePoseSwingResult(partial, { swing: [{ t: 0.2, u: 10, v: 10 }] }), partial);
});