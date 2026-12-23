// Live-camera placement guide: steady, level, light; pitch advice.
import test from "node:test";
import assert from "node:assert/strict";
import { frameStats, guideShape, guideState, motionBetween, rollFromGravity } from "../src/lib/cameraGuide.js";

/** Synthetic view down a pitch: green grass, beige strip narrowing upward. */
function view({ w = 96, h = 54, shift = 0, dark = false } = {}) {
  const d = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const half = 3 + (y / h) * 18, c = w / 2 + shift;
    const inStrip = y > h * 0.3 && Math.abs(x - c) < half;
    const [r, g, b] = inStrip ? [215, 190, 150] : [60, 150, 50];
    const k = dark ? 0.15 : 1, i = (y * w + x) * 4;
    d[i] = r * k; d[i + 1] = g * k; d[i + 2] = b * k; d[i + 3] = 255;
  }
  return { d, w, h };
}

test("steady, lit view with a centred pitch is GO", () => {
  const v = view(), a = frameStats(v.d, v.w, v.h), b = frameStats(v.d, v.w, v.h);
  assert.ok(a.pitch, "pitch strip found");
  assert.ok(Math.abs(a.pitch.cx - 0.5) < 0.05);
  const s = guideState({ light: b.light, motion: motionBetween(a.luma, b.luma), rollDeg: 2, pitch: b.pitch });
  assert.equal(s.ok, true);
  assert.ok(s.items.every((i) => i.ok));
});

test("moving, dark or tilted phone is never GO", () => {
  const v = view(), st = frameStats(v.d, v.w, v.h);
  assert.equal(guideState({ light: st.light, motion: 30, pitch: st.pitch }).ok, false);
  const dark = view({ dark: true }), ds = frameStats(dark.d, dark.w, dark.h);
  assert.equal(guideState({ light: ds.light, motion: 0, pitch: ds.pitch }).ok, false);
  const tilt = guideState({ light: st.light, motion: 0, rollDeg: 18, pitch: st.pitch });
  assert.equal(tilt.ok, false);
  assert.match(tilt.items.find((i) => i.id === "level").label, /tilted 18°/);
  assert.equal(guideState({}).ok, false, "no camera yet");
});

test("pitch off-centre is advice only, with the way to turn", () => {
  const v = view({ shift: 25 }), st = frameStats(v.d, v.w, v.h);
  const s = guideState({ light: st.light, motion: 0, pitch: st.pitch });
  assert.equal(s.ok, true);
  assert.match(s.items.find((i) => i.id === "pitch").label, /Turn the phone right/);
  const none = guideState({ light: 120, motion: 0, pitch: null, end: "batter" });
  assert.equal(none.ok, true);
  assert.match(none.items.find((i) => i.id === "pitch").label, /bowler's stumps/);
});

test("phone level from gravity in portrait and landscape, either sign convention", () => {
  assert.ok(Math.abs(rollFromGravity({ x: 0, y: 9.8 }, 0)) < 1e-9);
  assert.ok(Math.abs(rollFromGravity({ x: 0, y: -9.8 }, 0)) < 1e-9);
  assert.ok(Math.abs(rollFromGravity({ x: 9.8, y: 0 }, 90)) < 1e-6);
  assert.ok(Math.abs(Math.abs(rollFromGravity({ x: 1.7, y: 9.65 }, 0)) - 10) < 0.2);
  assert.equal(rollFromGravity({ x: 0.1, y: 0.2 }, 0), null, "lying flat");
  assert.equal(rollFromGravity({}, 0), null);
  assert.equal(motionBetween(null, new Uint8Array(2)), Infinity);
});

test("the guide sits where the stumps and batter stand in clips that measure well", () => {
  // Share of the picture height, from 16 upright phone clips: [far stumps' feet, batter's head].
  const clips = [[0.63, 0.55], [0.63, 0.56], [0.64, 0.56], [0.70, 0.62], [0.70, 0.60], [0.70, 0.58], [0.71, 0.57], [0.71, 0.56], [0.70, 0.55]];
  const { box, strip } = guideShape(1080, 1920);
  const foot = strip[0][1] / 1920;
  for (const [feet, head] of clips) {
    assert.ok(Math.abs(foot - feet) < 0.06, `feet ${feet} vs ${foot}`);
    assert.ok(Math.abs(box.y / 1920 - head) < 0.09, `head ${head} vs ${box.y / 1920}`);
  }
  for (const [w, h] of [[1080, 1920], [1920, 1080], [1280, 720]]) {
    const g = guideShape(w, h);
    assert.ok(g.box.y > 0 && g.box.x > 0 && g.box.y + g.box.h < h);
    assert.ok(g.strip.every(([x, y]) => x > 0 && x < w && y > 0 && y < h), JSON.stringify(g.strip));
    assert.ok(g.strip[2][0] - g.strip[3][0] > 3 * (g.strip[1][0] - g.strip[0][0]));
  }
});
