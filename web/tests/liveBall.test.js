import test from "node:test";
import assert from "node:assert/strict";
import {
  ballChip, ballsFromDeliveries, blankBall, fromDelivery, normalizeBalls,
  manualResult, overNumbers, reportFromBalls, runOutChance, runOutForBall, toDelivery,
} from "../src/lib/liveBall.js";
import { batSpeed } from "../src/lib/battingCharts.js";
import { switchBallHand } from "../src/lib/broadcast.js";
import { scoreByHand } from "../src/lib/clipEvents.js";
import { matchStats } from "../src/lib/match.js";
import { FIELD_PRESETS, fielderMetres } from "../src/lib/field.js";

test("every field preset has a keeper, a bowler and nine outfielders", () => {
  for (const preset of Object.values(FIELD_PRESETS)) {
    assert.equal(preset.fielders.length, preset.open ? 2 : 11, preset.key);   // net practice has nobody in the field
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

test("the score pad: wides, no-balls, byes and wickets score as the laws say", () => {
  const total = (o) => { const r = manualResult(o); return [r.runs, r.extraRuns]; };
  assert.deepEqual(total({ runs: 4 }), [4, 0]);
  assert.deepEqual(total({ runs: 2, extra: "wide" }), [0, 3]);
  assert.deepEqual(total({ runs: 4, extra: "noball" }), [4, 1]);
  assert.deepEqual(total({ runs: 0, extra: "bye" }), [0, 1]);
  assert.deepEqual(total({ runs: 4, extra: "legbye" }), [0, 4]);
  assert.deepEqual(manualResult({ runs: 4, extra: "wide", wicket: true }), { wicket: true, runs: 0, extra: "none", extraRuns: 0 });
  assert.equal(ballChip(blankBall(manualResult({ runs: 4, extra: "noball" }))), "Nb+4");
  assert.equal(ballChip(blankBall(manualResult({ runs: 4, extra: "bye" }))), "4B");
});

test("a wide or a no-ball does not use up a ball of the over", () => {
  const balls = [0, 0, "wide", 0, 0, "noball", 0, 0, 0].map((x) => blankBall(typeof x === "string" ? { extra: x, extraRuns: 1 } : {}));
  assert.deepEqual(overNumbers(balls), [1, 1, 1, 1, 1, 1, 1, 1, 2]);
  assert.deepEqual(ballsFromDeliveries(balls.map((b, i) => toDelivery(b, i))).map((b) => b.over), [1, 1, 1, 1, 1, 1, 1, 1, 2]);
});

test("what was not measured or typed stays unknown", () => {
  const seen = fromDelivery({ id: "a", runs: 1, contact: true }, 0);
  assert.equal(seen.lengthM, null);
  assert.equal(seen.bounce.x, null);
  assert.equal(seen.lengthLabel, null);
  assert.equal(seen.shot.angle, null);
  const typed = toDelivery(blankBall({ runs: 1, lengthM: null, lengthLabel: null, lineLabel: null, lineSide: null, bounce: { x: null, z: null }, shot: { angle: null, distance: 0 } }));
  assert.equal(typed.lengthM, null);
  assert.equal(typed.bounce, null);
  assert.equal(typed.angleDeg, null);
  assert.equal(typed.carry, null);
  assert.equal(batSpeed(typed), null);
  const report = reportFromBalls([blankBall({ runs: 1, shot: { angle: null, distance: 0 } })]);
  assert.equal(report.zones.reduce((a, z) => a + z.runs, 0), 0, "no direction, no zone");
});

test("a left-hander's ball keeps its own hand and side", () => {
  const b = fromDelivery({ id: "l", hand: "left", runs: 0, lengthM: 6, bounce: { x: -0.4, z: 6 } }, 0, { hand: "right" });
  assert.equal(b.hand, "left");
  assert.equal(b.lineSide, "off");
  const d = toDelivery(blankBall({ hand: "left", lengthM: 6, bounce: { x: 0.4, z: 6 } }));
  assert.equal(d.lineSide, "off");
  assert.equal(d.bounce.xr, 0.4);
  assert.equal(d.bounce.x, -0.4);
});

test("run-out risk needs runs that were run and a shot that is known", () => {
  const at = (runs, distance, angle = 45) => runOutForBall(blankBall({ runs, shot: { angle, distance } }), { fieldKey: "medium", hand: "right" });
  assert.equal(at(4, 60), null);
  assert.equal(at(0, 20), null);
  assert.equal(at(1, 0), null);
  assert.equal(at(1, 20, null), null);
  assert.ok(at(3, 30).pct > at(1, 30).pct, "more runs, more risk");
  assert.ok(at(1, 15).pct <= 80);
});

test("a four off a no-ball is the batter's four; four byes are not", () => {
  const row = (o) => toDelivery(blankBall(manualResult(o)));
  const s = matchStats([row({ runs: 4, extra: "noball" }), row({ runs: 4, extra: "bye" }), row({ runs: 6 })]);
  assert.equal(s.fours, 1);
  assert.equal(s.sixes, 1);
  assert.equal(s.runs, 15);
  assert.equal(s.balls, 2);
});

test("a hand-entered ball shows its corrected score everywhere, and keeps its side when the hand changes", () => {
  const typed = toDelivery(blankBall({ runs: 1, shot: { angle: 45, distance: 20 } }));
  const fixed = scoreByHand(typed, { type: "Leg-bye" });
  const row = fromDelivery(fixed, 0);
  assert.deepEqual([row.runs, row.extra, row.extraRuns], [0, "legbye", 1]);
  const left = switchBallHand(typed, "left").ball;
  assert.equal(left.hand, "left");
  assert.equal(left.angleDeg, 45, "cover is cover for either hand");
  assert.equal(fromDelivery(left, 0).hand, "left");
});
