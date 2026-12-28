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
  // Shot track on the same clock: it starts just after the delivery track ends.
  const shift = delivery[delivery.length - 1].t + 1 / 120 - full[18].t;
  const shotOnly = full.slice(18).map((p) => ({ ...p, t: p.t + shift }));
  const out = analyseTracks([delivery, shotOnly], { side: "bowling", n: 1, ms: 38 });
  assert.equal(out.ok, true, out.reason);
  assert.equal(out.ball.mergedTracks, true);
  assert.ok(out.ball.lengthZone, "delivery length survives the merge");
  assert.ok(Number.isFinite(out.ball.speed), "delivery pace survives the merge");
  assert.ok(Number.isFinite(out.ball.angleDeg), "shot angle survives the merge");
  assert.ok(out.ball.contact, "shot contact survives the merge");
});

test("tracks that cannot be the same ball are not merged", () => {
  const delivery = dotDelivery();
  const shotOnly = hitDelivery().slice(18);      // starts before the delivery has bounced
  const out = analyseTracks([delivery, shotOnly], { side: "bowling", n: 1, ms: 38 });
  assert.equal(out.ok, true, out.reason);
  assert.notEqual(out.ball.mergedTracks, true);
  assert.match(out.ball.mergeRejected, /before the bounce|before the delivery/);
  assert.ok(out.ball.lengthZone, "the delivery is still logged");
});

test("a slow throw hit sharply sideways keeps its bat contact (depth poorly read)", () => {
  // Backyard tennis-ball throw from the camera end: depth barely changes and the
  // ball never seems to reach the ground, then the bat sends it square.
  const world = [];
  for (let i = 0; i <= 31; i++) world.push({ t: i / 30, x: 0.3 + i * 0.003, y: 2.3 - i * 0.05, z: 22.7 - i * 0.2 });
  for (let k = 1; k <= 6; k++) world.push({ t: (31 + k) / 30, x: 0.4 + k * 0.5, y: 1.3 + k * 0.25, z: 16.5 - k * 0.05 });
  const r = analyseDelivery(world, { side: "batting", hand: "right" });
  assert.equal(r.ok, true);
  assert.equal(r.ball.contact, true);
  assert.ok(r.ball.path.length < world.length, "the shot starts at contact, not at release");
  assert.ok(r.ball.angleDeg > 0, "off side for a right-hander");
});

test("far, few-pixel delivery with flat noisy depth is not read as a shot", async () => {
  // Field report (720x1280, batter 40 px wide): depth from ball size is noise,
  // so the track does not seem to come down the pitch. Its height still falls
  // from release (1.6 m) to the ground: that is a delivery, never a "Defensive"
  // shot with bat contact.
  const { analyseDelivery } = await import("../src/lib/delivery.js");
  const world = Array.from({ length: 13 }, (_, i) => ({
    t: 0.2 + i / 60, x: 0.1 + 0.01 * Math.sin(i), y: 1.6 - i * 0.11, z: 9 + 0.4 * Math.sin(i * 1.7),
  }));
  const out = analyseDelivery(world, { side: "batting", hand: "left" });
  assert.ok(!out.ok || out.ball.contact !== true, `delivery logged as a shot: ${out.ball?.shot}`);
});

test("engine says the swing came after the track: no shot and no contact are invented", () => {
  // IMG_3235, camera behind the bowler: a ball arcing gently away along the line
  // of sight. Without the hint the whole track used to become a "cut shot"
  // starting at contact; the engine had timed the swing after the track ended.
  const world = at(44, (t) => ({ x: -0.6 - 0.8 * t, y: 1.6 + 2.2 * t - 0.5 * G * t * t, z: 6 + 1.2 * t }), 1 / 60);
  const unhinted = analyseDelivery(world, { side: "batting", hand: "right" });
  assert.equal(unhinted.ok && unhinted.ball.contact, true, "fixture reproduces the old false shot");
  const hinted = analyseDelivery(world, { side: "batting", hand: "right", trackIsDelivery: true });
  if (hinted.ok) {
    assert.notEqual(hinted.ball.contact, true);
    assert.ok(!hinted.ball.shotResult, "no shot from a delivery-only track");
  }
  const tracks = analyseTracks([world], { side: "batting", hand: "right", trackIsDelivery: true });
  if (tracks.ok) assert.notEqual(tracks.ball.contact, true);
});

test("Both mode: a delivery with no shot keeps pace and length, invents no shot", () => {
  const out = analyseTracks([dotDelivery()], { side: "both", n: 1, ms: 40 });
  const bowl = analyseTracks([dotDelivery()], { side: "bowling", n: 1, ms: 40 });
  assert.equal(out.ok, bowl.ok, out.reason);
  if (!out.ok) return;
  assert.equal(out.ball.side, "both");
  assert.equal(out.ball.lengthZone, bowl.ball.lengthZone);
  assert.equal(out.ball.speed, bowl.ball.speed);
  assert.notEqual(out.ball.contact, true);
  assert.equal(out.ball.exitSpeed ?? null, null);
});

test("Both mode: a hit ball carries the shot as well", () => {
  const out = analyseTracks([hitDelivery()], { side: "both", n: 1, ms: 40 });
  const bat = analyseTracks([hitDelivery()], { side: "batting", n: 1, ms: 40 });
  assert.equal(out.ok, true, out.reason);
  assert.equal(out.ball.side, "both");
  if (bat.ok && bat.ball.contact) {
    assert.equal(out.ball.contact, true);
    assert.ok(Number.isFinite(out.ball.angleDeg));
  }
});

test("Both mode: nothing tracked is refused, not filled in", () => {
  assert.equal(analyseTracks([[]], { side: "both" }).ok, false);
});

test("a detector-measured contact is not pushed back to frame 0 by the shot-only guess", () => {
  // IMG_3342: a soft bat check leaves no sharp pixel kink. The geometric
  // shot-only rule would move the contact to the first frame (the bowler's
  // release) and then refuse the whole track. The person model timed the contact
  // near the end; that is measured evidence and must be kept (bounce gate still
  // applies).
  const world = at(37, (t) => ({ x: -0.1 + 0.4 * t, y: 0.6 + 2.2 * t, z: 16 + 1.5 * t }), 1 / 60);
  const hint = 33 / 60;
  const unhinted = analyseDelivery(world, { side: "batting", hand: "right" });
  const hinted = analyseDelivery(world, { side: "batting", hand: "right", contactT: hint });
  assert.equal(hinted.ok, true, hinted.reason);
  assert.ok(Math.abs(hinted.ball.contactT - hint) < 0.02,
    `contact moved to ${hinted.ball.contactT} instead of the measured ${hint}`);
  assert.equal(hinted.ball.contact, true);
  // With no measured time the old geometric reading is still allowed.
  assert.notEqual(unhinted.ball?.contactT, hint);
});

test("a measured no-contact verdict is not overridden by a pixel-path kink", () => {
  const ys = [1, .8, .6, .4, .3, .45, .7, 1.1, 1.4, 1.6, .45, .7, 1.1, 1.4, 1.6];
  const world = ys.map((y, i) => ({ t: i / 60, x: i * .1, y, z: i * .3 }));
  assert.equal(analyseDelivery(world, { side: "batting", hand: "right" }).ball.contact, true);
  const refused = analyseDelivery(world, { side: "batting", hand: "right", noContact: true });
  assert.equal(refused.ok, false);
  assert.doesNotMatch(refused.reason, /shot/i);
});
