import test from "node:test";
import assert from "node:assert/strict";
import { analyseDelivery, analyseTracks } from "../src/lib/delivery.js";

const G = 9.81;
const at = (n, fn, dt = 1 / 120) =>
  Array.from({ length: n }, (_, i) => ({ t: i * dt, ...fn(i * dt) }));

/** A ball from release to a bounce, then rolling along the ground. */
function dotDelivery() {
  return at(90, (t) => {
    const y = 2 - 0.5 * G * t * t;
    return {
      x: 0.4 - 0.3 * t,
      y: Math.max(0.0357, y),
      z: 20.12 - 28 * t,
    };
  });
}

/** Descending ball, bat contact, then a clean rising shot. */
function hitDelivery() {
  const pre = at(18, (t) => ({ x: 0, y: 1.8 - 4 * t, z: 10 - 20 * t }));
  const contact = { t: 18 / 120, x: 0, y: 1, z: 2 };
  const post = at(32, (t) => ({
    x: 10 * t,
    y: 1 + 12 * t - 0.5 * G * t * t,
    z: 2 + 18 * t,
  }), 1 / 120).map((p) => ({ ...p, t: p.t + contact.t }));
  return [...pre, contact, ...post];
}

test("a missed delivery is a dot ball in batting mode, not an error", () => {
  const world = dotDelivery();
  const out = analyseDelivery(world, { side: "batting", n: 1, ms: 40 });
  assert.equal(out.ok, true, out.reason);
  assert.equal(out.ball.runs, 0);
  assert.equal(out.ball.dot, true);
  assert.equal(out.ball.side, "batting");
  assert.equal(out.ball.speed, null);           // never invent batting speed
  assert.equal(out.ball.shot, "NO CONTACT");
  assert.match(out.ball.runDetail.reason, /No bat contact/);
});

test("a bowled delivery with no contact still logs in bowling mode", () => {
  const out = analyseDelivery(dotDelivery(), { side: "bowling", n: 1, ms: 30 });
  assert.equal(out.ok, true, out.reason);
  assert.equal(out.ball.side, "bowling");
  assert.equal(out.ball.runs, 0);
  assert.equal(out.ball.dot, true);
  assert.ok(Number.isFinite(out.ball.speed));
  assert.ok(out.ball.lengthZone);
  assert.equal(out.ball.shot, "DOT BALL");
});

test("bat contact produces a real batting record", () => {
  const out = analyseDelivery(hitDelivery(), { side: "batting", n: 1, ms: 22 });
  assert.equal(out.ok, true, out.reason);
  assert.equal(out.ball.contact, true);
  assert.ok(Number.isFinite(out.ball.speed));
  assert.ok(out.ball.power > 0);
  assert.ok(Number.isFinite(out.ball.angleDeg));
  assert.notEqual(out.ball.shot, "NO CONTACT");
});

test("a static or empty track is still rejected", () => {
  assert.equal(analyseDelivery([], {}).ok, false);
  const still = at(20, () => ({ x: 0, y: 1, z: 10 }));
  assert.equal(analyseDelivery(still, { side: "bowling" }).ok, false);
});

test("a split delivery track and shot track are merged into one ball", () => {
  const delivery = dotDelivery();
  const full = hitDelivery();
  const shotOnly = full.slice(18);               // starts at bat contact
  const out = analyseTracks([delivery, shotOnly], { side: "bowling", n: 1, ms: 38 });
  assert.equal(out.ok, true, out.reason);
  assert.equal(out.ball.mergedTracks, true);
  assert.ok(out.ball.lengthZone, "delivery length survives the merge");
  assert.ok(Number.isFinite(out.ball.speed), "delivery pace survives the merge");
  assert.ok(Number.isFinite(out.ball.angleDeg), "shot angle survives the merge");
  assert.ok(out.ball.contact, "shot contact survives the merge");
});
