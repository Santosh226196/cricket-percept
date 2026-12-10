import test from "node:test";
import assert from "node:assert/strict";
import { clipSegmentsFromTracks } from "../src/lib/clipSegments.js";

const track = (start, count = 8, step = 1 / 30) => Array.from({ length: count }, (_, i) => ({
  t: start + i * step,
  u: 100 + i * 4,
  v: 200 + i * 3,
  d: 6,
}));

test("clip track candidates expose separate delivery timing ranges", () => {
  const segments = clipSegmentsFromTracks({
    pts: track(0),
    alternatives: [{ pts: track(0.08) }, { pts: track(4.5) }],
  });

  assert.equal(segments.length, 2);
  assert.equal(segments[0].start, 0);
  assert.ok(Math.abs(segments[0].end - (0.08 + 7 / 30)) < 1e-9);
  assert.equal(segments[0].trackCount, 2);
  assert.equal(segments[1].start, 4.5);
  assert.ok(Math.abs(segments[1].end - 4.733333333333333) < 1e-9);
});

test("short or malformed tracks are not shown as delivery candidates", () => {
  const segments = clipSegmentsFromTracks({
    pts: [{ t: 1, u: 2, v: 3, d: 1 }, { t: 1.1, u: 3, v: 4, d: 1 }],
    alternatives: [{ pts: [{ t: NaN }, { t: 2 }, { t: 3 }, { t: 4 }] }],
  });

  assert.deepEqual(segments, []);
});

test("clip timing remains absolute when analysis starts later in the video", () => {
  const segments = clipSegmentsFromTracks({ pts: track(12.25) });

  assert.equal(segments[0].start, 12.25);
  assert.ok(Math.abs(segments[0].end - 12.483333333333333) < 1e-9);
});