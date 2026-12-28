import test from "node:test";
import assert from "node:assert/strict";
import { directionSpread, steadySizes } from "../src/lib/clipAnalysis.js";
import { SHOT_CATALOG } from "../src/lib/shotCatalog.js";
import { measuredShotType, shotBoard } from "../src/lib/shotFusion.js";
import { wheelState } from "../src/lib/wheelState.js";

const hit = { contact: true, angleDeg: 20, launchAngle: 6, speed: 85, carry: 20, side: "batting" };
const rows = (b) => b.families.flatMap((g) => g.shots);

test("the shot board lists the whole catalogue, not the video model's ten classes", () => {
  for (const ball of [null, hit]) assert.equal(rows(shotBoard(ball)).length, SHOT_CATALOG.length);
  assert.ok(SHOT_CATALOG.length > 40);
});

test("the board's top shot is the name the app gives the ball", () => {
  const b = shotBoard(hit);
  assert.equal(b.topId, measuredShotType(hit).id);
  assert.equal(rows(b).filter((s) => s.state === "top").length, 1);
  assert.ok(rows(b).filter((s) => s.state === "blocked").every((s) => s.needs.length));
});

test("a miss gets no shot shares and an explained, empty wheel", () => {
  const miss = { ...hit, missed: true };
  assert.equal(shotBoard(miss).measured, false);
  assert.equal(shotBoard(miss).topId, null);
  assert.equal(wheelState(miss).kind, "miss");
});

test("every ball has a wheel state; weak ones are never shown as measured", () => {
  assert.equal(wheelState(null).kind, "empty");
  assert.equal(wheelState(hit).kind, "ok");
  assert.equal(wheelState({ ...hit, directionQuality: { ok: false, approx: true } }).kind, "approx");
  assert.equal(wheelState({ ...hit, untrusted: true, trustReason: "Weak tracking" }).kind, "held");
  const none = wheelState({ contact: false, trustReason: "Ball not tracked" });
  assert.equal(none.kind, "none");
  assert.equal(none.text, "Ball not tracked");
});

test("one blurred size reading is replaced by its neighbours, a steady trend is kept", () => {
  const pts = Array.from({ length: 12 }, (_, i) => ({ t: i / 60, d: 14 + 0.4 * i }));
  assert.deepEqual(steadySizes(pts), pts);
  const bad = pts.map((p, i) => (i === 6 ? { ...p, d: 4 } : p));
  assert.ok(Math.abs(steadySizes(bad)[6].d - pts[6].d) < 1);
});

test("direction spread is small when the sizes agree and large when they do not", () => {
  const track = (jit) => [Array.from({ length: 16 }, (_, i) => ({ t: i / 60, d: 14 + (i > 4 ? jit * (i % 2 ? 1 : -1) : 0) }))];
  const read = ([p]) => 20 * p.slice(5).reduce((a, q) => a + q.d - 14, 0) / 11;
  assert.ok(directionSpread(read, track(0), 0.07) < 1);
  assert.ok(directionSpread(read, track(3), 0.07) > 20);
  assert.equal(directionSpread(() => null, track(0), 0.07), null);
});
