import test from "node:test";
import assert from "node:assert/strict";
import { iou, buildTracks, pickTrack, trackNearest, pointAt, batLine, pathStats, ballTrail, batDirection, BAT_TO_BODY } from "../src/lib/playerTrack.js";

test("batDirection gives a wheel angle at contact: 0 straight, sign by hand", () => {
  const kp = (dx) => {
    const k = Array.from({ length: 33 }, () => ({ x: 0, y: 0, v: 0.9 }));
    k[13] = { x: 100, y: 100, v: 0.9 }; k[15] = { x: 100 + dx, y: 150, v: 0.9 };
    k[14] = { x: 120, y: 100, v: 0.9 }; k[16] = { x: 120 + dx, y: 150, v: 0.9 };
    return k;
  };
  const tr = buildTracks([{ t: 1, dets: [{ box: box(80, 50, 60, 200), kp: kp(0) }] }])[0];
  const straight = batDirection(tr, 1, "right");
  assert.equal(straight.angleDeg, 0);
  const lean = buildTracks([{ t: 1, dets: [{ box: box(80, 50, 60, 200), kp: kp(40) }] }])[0];
  assert.ok(batDirection(lean, 1, "right").angleDeg < 0);
  assert.ok(batDirection(lean, 1, "left").angleDeg > 0);
  assert.equal(batDirection(lean, 5, "right"), null);   // no point near contact
});

const box = (x, y, w = 40, h = 100) => ({ x, y, w, h });

test("iou is 1 for identical boxes, 0 for disjoint ones", () => {
  assert.equal(iou(box(0, 0), box(0, 0)), 1);
  assert.equal(iou(box(0, 0), box(500, 500)), 0);
  assert.ok(Math.abs(iou(box(0, 0, 10, 10), box(5, 0, 10, 10)) - 1 / 3) < 1e-9);
});

test("a person who keeps moving slightly keeps one track id", () => {
  const frames = [0, 0.1, 0.2, 0.3].map((t, i) => ({ t, dets: [{ box: box(100 + i * 2, 50), score: 0.9 }] }));
  const tracks = buildTracks(frames);
  assert.equal(tracks.length, 1);
  assert.equal(tracks[0].points.length, 4);
});

test("two people stay on separate tracks even when they cross", () => {
  const frames = [];
  for (let i = 0; i < 6; i++) {
    const t = i * 0.1;
    frames.push({ t, dets: [{ box: box(100 + i * 10, 50) }, { box: box(400 - i * 10, 50) }] });
  }
  const tracks = buildTracks(frames);
  assert.equal(tracks.length, 2);
  for (const tr of tracks) assert.equal(tr.points.length, 6);
});

test("a track survives a short gap but a long gap starts a new track", () => {
  const seen = buildTracks([
    { t: 0, dets: [{ box: box(100, 50) }] },
    { t: 0.2, dets: [] },
    { t: 0.3, dets: [{ box: box(101, 50) }] },
  ]);
  assert.equal(seen.length, 1);
  const apart = buildTracks([
    { t: 0, dets: [{ box: box(100, 50) }] },
    { t: 2, dets: [{ box: box(101, 50) }] },
  ]);
  assert.equal(apart.length, 2);
});

test("a click picks the person under it, the smallest box if they overlap", () => {
  const tracks = buildTracks([{
    t: 1,
    dets: [{ box: box(100, 50, 60, 200) }, { box: box(120, 80, 30, 90) }],
  }]);
  assert.equal(pickTrack(tracks, 130, 100, 1), 2);      // inside both: the smaller one
  assert.equal(pickTrack(tracks, 105, 60, 1), 1);       // only the big one
  assert.equal(pickTrack(tracks, 900, 900, 1), null);   // nobody there
});

test("trackNearest and pointAt follow the time, not just the frame", () => {
  const tracks = buildTracks([
    { t: 0, dets: [{ box: box(0, 0) }] },
    { t: 0.4, dets: [{ box: box(10, 0) }] },
  ]);
  assert.equal(tracks.length, 1);
  assert.equal(pointAt(tracks[0], 0.35).t, 0.4);
  assert.equal(pointAt(tracks[0], 0.9), null);
  assert.equal(trackNearest(tracks, 20, 50, 0.05), 1);
  assert.equal(trackNearest(tracks, 20, 50, 5), null);
});

test("batLine lies along the forearms, sized from the body height", () => {
  const kp = Array.from({ length: 33 }, () => ({ x: 0, y: 0, v: 0.9 }));
  kp[13] = { x: 100, y: 100, v: 0.9 }; kp[15] = { x: 100, y: 150, v: 0.9 };   // left arm straight down
  kp[14] = { x: 120, y: 100, v: 0.9 }; kp[16] = { x: 120, y: 150, v: 0.9 };   // right arm straight down
  const bat = batLine(kp, 350);
  assert.ok(bat);
  assert.equal(bat.grip.x, 110);
  assert.equal(bat.grip.y, 150);
  assert.ok(Math.abs(bat.tip.x - 110) < 1e-6);                                  // straight down
  assert.ok(Math.abs(bat.tip.y - (150 + 350 * BAT_TO_BODY)) < 1e-6);
  assert.ok(Math.abs(bat.angleDeg) < 1e-6);
});

test("batLine needs a visible arm", () => {
  const kp = Array.from({ length: 33 }, () => ({ x: 0, y: 0, v: 0.05 }));
  assert.equal(batLine(kp, 300), null);
});

test("pathStats measures distance in body-heights and peak speed", () => {
  const pts = [0, 0.1, 0.2].map((t, i) => ({ t, x: i * 50, y: 0, h: 100 }));
  const s = pathStats(pts);
  assert.equal(s.frames, 3);
  assert.equal(s.distance, 1);          // 100 px over a 100 px body
  assert.equal(s.net, 1);
  assert.equal(s.maxSpeed, 5);          // 0.5 body-heights per 0.1 s
});

test("pathStats copes with too few points", () => {
  assert.deepEqual(pathStats([]).distance, 0);
  assert.equal(pathStats([{ t: 0, x: 1, y: 1, h: 10 }]).frames, 1);
});

test("ballTrail keeps the recent points only", () => {
  const pts = [{ t: 0.1 }, { t: 0.5 }, { t: 0.9 }, { t: 1.4 }];
  assert.deepEqual(ballTrail(pts, 1.0, 0.6).map((p) => p.t), [0.5, 0.9]);
});
