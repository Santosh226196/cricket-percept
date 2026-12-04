import test from "node:test";
import assert from "node:assert/strict";
import { rankBallTracks, stitchTracks, rankStitchedTracks } from "../src/lib/autoDetect.js";

const W = 360;

test("a bent delivery-plus-shot track is kept", () => {
  // A real ball bends at the bounce and again at the bat. The old 0.8
  // straightness gate threw those tracks away.
  const pts = Array.from({ length: 40 }, (_, i) => ({
    i,
    t: i / 30,
    u: 30 + i * 6,
    v: i < 20 ? 90 + i * 5 : 190 - (i - 20) * 4,
    d: 6,
  }));
  const ranked = rankBallTracks([{ pts }], { w: W });
  assert.equal(ranked.length, 1);
  assert.ok(ranked[0].score > 0);
});

test("a tiny jittery blob is not a ball track", () => {
  const pts = Array.from({ length: 20 }, (_, i) => ({
    i,
    t: i / 30,
    u: 100 + (i % 2) * 8,
    v: 100 + (i % 3) * 6,
    d: 6,
  }));
  assert.equal(rankBallTracks([{ pts }], { w: W }).length, 0);
});

test("a delivery fragmented by missed detections is stitched into one track", () => {
  // Two fragments of the same ball, separated by a short gap. Neither alone
  // reaches the bounce; together they do.
  const first = Array.from({ length: 10 }, (_, i) => ({
    i, t: i / 50, u: 100 + i * 5, v: 120 + i * 12, d: 8,
  }));
  const second = Array.from({ length: 10 }, (_, i) => ({
    i: i + 16, t: (i + 16) / 50, u: 155 + i * 3, v: 250 + i * 2, d: 6,
  }));
  const joined = stitchTracks([{ pts: first }, { pts: second }], { w: W });
  assert.equal(joined.length, 1);
  assert.equal(joined[0].pts.length, 20);
  assert.ok(joined[0].pts[19].t > joined[0].pts[0].t);
});

test("stitching never discards a good clean track", () => {
  const clean = Array.from({ length: 24 }, (_, i) => ({
    i, t: i / 30, u: 40 + i * 7, v: 80 + i * 6, d: 6,
  }));
  const far = Array.from({ length: 10 }, (_, i) => ({
    i: i + 40, t: (i + 40) / 30, u: 300 - i * 2, v: 40 + i, d: 5,
  }));
  const ranked = rankStitchedTracks([{ pts: clean }, { pts: far }], { w: W });
  assert.ok(ranked.some((t) => t.pts.length === clean.length));
});
