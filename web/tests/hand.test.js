// Batter for this ball: RH / LH works for every logged ball.
import test from "node:test";
import assert from "node:assert/strict";
import { switchBallHand } from "../src/lib/broadcast.js";
import { wicketOnlyBall } from "../src/lib/clipEvents.js";

test("ball without a stored flight is mirrored, not refused", () => {
  const b = { id: "1", n: 1, side: "batting", hand: "right", contact: true, angleDeg: 40, shot: "Cover", line: "Outside off", lineSide: "off", runs: 4, fallbacks: [] };
  const r = switchBallHand(b, "left");
  assert.equal(r.how, "mirrored");
  assert.equal(r.ball.hand, "left");
  assert.equal(r.ball.angleDeg, -40);
  assert.equal(r.ball.shot, "Mid-wicket");          // from the angle: -40° is mid-wicket (mirror of cover)
  assert.equal(r.ball.line, "Down leg");
  assert.equal(r.ball.lineSide, "leg");
  assert.equal(r.ball.runs, 4);
  // and back again gives the original labels
  const back = switchBallHand(r.ball, "right").ball;
  assert.equal(back.shot, "Cover");
  assert.equal(back.line, "Outside off");
  assert.equal(back.angleDeg, 40);
  assert.equal(back.fallbacks.filter((f) => f.id === "hand-mirrored").length, 1);
});

test("free-text shot labels are mirrored word by word", () => {
  const b = { hand: "right", contact: true, shot: "DEEP MID-WICKET", line: "Off stump", fallbacks: [] };
  const r = switchBallHand(b, "left").ball;
  assert.equal(r.shot, "DEEP COVER");
  assert.equal(r.line, "Leg stump");
});

test("bowled-only ball can change hand and stays OUT", () => {
  const b = wicketOnlyBall({ kind: "bowled", t: 8.2 }, { n: 1 });
  const r = switchBallHand(b, "left");
  assert.equal(r.ball.hand, "left");
  assert.equal(r.ball.runs, -1);
  assert.equal(r.ball.shot, "BOWLED");
});

test("same hand or a bad value changes nothing", () => {
  const b = { hand: "right", shot: "Cover" };
  assert.equal(switchBallHand(b, "right").how, "same");
  assert.equal(switchBallHand(b, "both"), null);
  assert.equal(switchBallHand(null, "left"), null);
});
