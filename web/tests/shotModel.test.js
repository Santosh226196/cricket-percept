import test from "node:test";
import assert from "node:assert/strict";
import { detectPoseOnServer, predictShotOnServer } from "../src/lib/serverEngine.js";

test("predictShotOnServer sends the requested analysis window and returns model probabilities", async () => {
  const real = globalThis.fetch;
  let called = null;
  try {
    globalThis.fetch = async (url, options) => {
      called = { url, options };
      return new Response(JSON.stringify({
        ok: true,
        prediction: "Cover drive",
        confidence: 82.5,
        top: [{ label: "Cover drive", confidence: 82.5 }],
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    };
    const blob = new Blob(["video"], { type: "video/mp4" });
    const res = await predictShotOnServer(blob, { startSeconds: 3, endSeconds: 6 });
    assert.equal(res.ok, true);
    assert.equal(res.prediction, "Cover drive");
    assert.equal(called.url, "/predict-shot?start_seconds=3&end_seconds=6");
    assert.equal(called.options.method, "POST");
  } finally {
    globalThis.fetch = real;
  }
});

test("predictShotOnServer reports a structured failure instead of throwing", async () => {
  const real = globalThis.fetch;
  try {
    globalThis.fetch = async () => new Response("plain text", { status: 200 });
    const res = await predictShotOnServer(new Blob(["video"]), {});
    assert.equal(res.ok, false);
    assert.match(res.reason, /JSON/);
  } finally {
    globalThis.fetch = real;
  }
});

test("detectPoseOnServer sends the window and returns player/bone frames", async () => {
  const real = globalThis.fetch;
  let called = null;
  try {
    globalThis.fetch = async (url, options) => {
      called = { url, options };
      return new Response(JSON.stringify({
        ok: true, peopleSeen: 1, frameCount: 2,
        joints: ["nose"], bones: [[5, 7]],
        frames: [{ t: 0, people: [{ box: [1, 2, 3, 4], keypoints: [[1, 2, 0.9], [3, 4, 0.9]] }], balls: [] }],
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    };
    const res = await detectPoseOnServer(new Blob(["video"], { type: "video/mp4" }), { startSeconds: 1, endSeconds: 3, maxFrames: 40 });
    assert.equal(res.ok, true);
    assert.equal(res.peopleSeen, 1);
    assert.deepEqual(res.bones, [[5, 7]]);
    assert.equal(called.url, "/detect-pose?start_seconds=1&end_seconds=3&max_frames=40");
    assert.equal(called.options.method, "POST");
  } finally {
    globalThis.fetch = real;
  }
});

test("detectPoseOnServer reports a structured failure instead of throwing", async () => {
  const real = globalThis.fetch;
  try {
    globalThis.fetch = async () => new Response("plain text", { status: 200 });
    const res = await detectPoseOnServer(new Blob(["video"]), {});
    assert.equal(res.ok, false);
    assert.match(res.reason, /JSON/);
  } finally {
    globalThis.fetch = real;
  }
});
