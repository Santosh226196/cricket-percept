import test from "node:test";
import assert from "node:assert/strict";
import {
  ballChip, ballsFromDeliveries, blankBall, fromDelivery, normalizeBalls,
  reportFromBalls, runOutChance, toDelivery,
} from "../src/lib/liveBall.js";
import { FIELD_PRESETS, fielderMetres } from "../src/lib/field.js";

test("every field preset has a keeper, a bowler and nine outfielders", () => {
  for (const preset of Object.values(FIELD_PRESETS)) {
    assert.equal(preset.fielders.length, 11, preset.key);
    assert.equal(preset.fielders.filter((f) => f.role === "keeper").length, 1);
    assert.equal(preset.fielders.filter((f) => f.role === "bowler").length, 1);
  }
});

test("shared field positions mirror for a left-hander", () => {
  const cover = FIELD_PRESETS.attacking.fielders.find((f) => f.name === "Cover");
  const right = fielderMetres(cover, "right");
  const left = fielderMetres(cover, "left");
  assert.ok(right.x > 0, "cover is off side for a right-hander");
  assert.ok(left.x < 0, "the same field mirrors for a left-hander");
  assert.equal(right.z, left.z);
});

test("auto deliveries adapt into canonical broadcast balls", () => {
  const delivery = {
    id: "d1", runs: 4, batterRuns: 4, legalBall: true, shot: "Cover",
    angleDeg: 44, carry: 58, power: 81, speed: 87,
    lengthM: 6.2, lengthZone: "Good length", line: "Outside off", lineSide: "off",
    movement: "Outswinger", moveCm: 9, swingKind: "out",
    bounce: { x: 0.6, z: 6.2, xr: 0.6 },
    report: { release: { x: 0.3, y: 2, z: 20.12 }, bounce: { x: 0.6, z: 6.2, xr: 0.6 } },
    runDetail: { reason: "Measured cover drive" },
  };
  const ball = fromDelivery(delivery, 2, { hand: "right" });
  assert.equal(ball.ball, 3);
  assert.equal(ball.over, 1);
  assert.equal(ball.bounce.x, 0.6);
  assert.equal(ball.shot.angle, 44);
  assert.equal(ball.shot.distance, 58);
  assert.equal(ball.shot.power, 81);
  assert.equal(ball.runs, 4);
  assert.equal(ballsFromDeliveries([delivery], "right").length, 1);
});

test("manual balls convert to scorecard deliveries including extras", () => {
  const wide = blankBall({ runs: 0, extra: "wide", extraRuns: 1 });
  const d = toDelivery(wide);
  assert.equal(d.legalBall, false);
  assert.equal(d.runs, 1);
  assert.equal(d.extras, 1);
  assert.equal(ballChip(wide), "Wd");

  const six = blankBall({ runs: 6, shot: { angle: 12, distance: 72, height: "air", power: 92 } });
  const s = toDelivery(six);
  assert.equal(s.runs, 6);
  assert.equal(s.angleDeg, 12);
  assert.equal(s.carry, 72);
  assert.equal(s.legalBall, true);
});

test("report reads run zones, dot % and extras from the same balls", () => {
  const balls = [
    blankBall({ ball: 1, runs: 0 }),
    blankBall({ ball: 2, runs: 4, shot: { angle: 44, distance: 58, height: "air" } }),
    blankBall({ ball: 3, runs: 2, shot: { angle: -42, distance: 35, height: "ground" } }),
    blankBall({ ball: 4, extra: "wide", extraRuns: 1 }),
    blankBall({ ball: 5, wicket: true }),
  ];
  const r = reportFromBalls(balls, { fieldKey: "attacking" });
  assert.equal(r.balls, 5);
  assert.equal(r.legalBalls, 4);
  assert.equal(r.runs, 7);
  assert.equal(r.wickets, 1);
  assert.equal(r.dotPct, 25);
  assert.equal(r.extras.wide, 1);
  assert.equal(r.zones.find((z) => z.zone === "Cover").runs, 4);
});

test("run-out chance falls as the nearest fielder gets further away", () => {
  const close = runOutChance({ nearestM: 8, runs: 1 });
  const far = runOutChance({ nearestM: 42, runs: 1 });
  assert.ok(close.pct > far.pct);
  assert.equal(runOutChance({ nearestM: 8, runs: 0 }).pct, 0);
});

test("JSON import accepts an array or a balls envelope and clamps values", () => {
  const rows = normalizeBalls({ balls: [{ ball: 2, lengthM: 99, runs: 4, bounce: { x: 0.4, z: 5 } }] });
  assert.equal(rows.length, 1);
  assert.equal(rows[0].ball, 2);
  assert.ok(rows[0].lengthM <= 20.12);
  assert.equal(rows[0].bounce.z, 5);
  assert.deepEqual(normalizeBalls(null), []);
});
