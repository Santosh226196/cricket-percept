// The game replay must show exactly what the run prediction says.
import test from "node:test";
import assert from "node:assert/strict";
import { buildReplay, pathAt } from "../src/lib/gameReplay.js";
import { launchForTarget, predictRuns } from "../src/lib/runPredict.js";

const predict = (angleDeg, distanceM, type = "ground", opts = {}) =>
  predictRuns(launchForTarget({ angleDeg, distanceM, type }).launch, { ropeM: 65, ...opts });

test("runs shown at the end equal the predicted runs, for every kind of shot", () => {
  const shots = [[0, 25], [30, 40], [-45, 55], [70, 20], [10, 90, "high"], [-30, 80, "high"], [20, 35, "lofted"], [0, 6]];
  for (const [a, d, type] of shots) {
    const p = predict(a, d, type);
    const r = buildReplay(p);
    assert.equal(r.runsAt(r.duration), p.runs, `${a}° ${d} m ${type || "ground"}: ${p.label}`);
    assert.equal(r.result.runs, p.runs);
    assert.ok(r.duration > 0 && r.duration < 30);
  }
});

test("a boundary counts only when the ball reaches the rope", () => {
  const p = predict(10, 90, "high");
  assert.ok(p.runs === 6 || p.runs === 4, p.label);
  const r = buildReplay(p);
  const tb = r.events.find((e) => e.kind === "boundary").t;
  assert.equal(r.runsAt(tb - 0.01), 0);
  assert.equal(r.runsAt(tb), p.runs);
  const b = r.ballAt(tb);
  assert.ok(Math.abs(Math.hypot(b.x, b.z) - 65) < 1.5, `ball at ${Math.hypot(b.x, b.z)} m`);
});

test("the fielder the model picked runs from his place to where he reaches the ball, on time", () => {
  const p = predict(30, 40);
  assert.ok(p.fielder, p.label);
  const r = buildReplay(p);
  const at = (t) => r.fieldersAt(t).find((f) => f.name === p.fielder.name);
  assert.ok(Math.hypot(at(0).x - p.fielder.from.x, at(0).z - p.fielder.from.z) < 0.01);
  const f = at(p.fielder.atT);
  assert.ok(Math.hypot(f.x - p.fielder.at.x, f.z - p.fielder.at.z) < 0.01);
  const b = r.ballAt(p.fielder.atT - 0.01);
  assert.ok(Math.hypot(b.x - p.fielder.at.x, b.z - p.fielder.at.z) < 1.5, "the ball meets the fielder");
});

test("each run completes at the model's time and the batters swap ends", () => {
  const p = predict(-45, 55);
  assert.ok(p.runs >= 1 && p.runs <= 3, p.label);
  const r = buildReplay(p);
  for (let k = 0; k < p.runs; k++) {
    const t = p.timeline.runS[k];
    assert.equal(r.runsAt(t - 0.01), k);
    assert.equal(r.runsAt(t), k + 1);
  }
  const [s0] = r.runnersAt(0), [s1] = r.runnersAt(p.timeline.runS[0]);
  assert.ok(s0.z < 2 && s1.z > 18, "striker reaches the other end after one run");
});

test("off side is on the right for a right-hander and on the left for a left-hander", () => {
  const p = predict(40, 30);
  const t = Math.min(0.5, p.path[p.path.length - 1].t);     // in flight, before any fielder
  assert.ok(buildReplay(p, { hand: "right" }).ballAt(t).x > 0);
  assert.ok(buildReplay(p, { hand: "left" }).ballAt(t).x < 0);
  const cover = buildReplay(p).field.find((f) => /cover/i.test(f.name));
  if (cover) assert.ok(cover.x > 0 && buildReplay(p, { hand: "left" }).field.find((f) => f.name === cover.name).x < 0);
  assert.equal(buildReplay(p).result.region, buildReplay(p, { hand: "left" }).result.region);
});

test("a ball with no prediction gives no replay; pathAt clamps to the ends", () => {
  assert.equal(buildReplay(null), null);
  assert.equal(buildReplay({ path: [] }), null);
  const path = [{ t: 0, x: 0, y: 1, z: 0 }, { t: 1, x: 10, y: 0, z: 10 }];
  assert.deepEqual([pathAt(path, -1).x, pathAt(path, 0.5).x, pathAt(path, 9).x], [0, 5, 10]);
});
