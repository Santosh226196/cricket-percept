import test from "node:test";
import assert from "node:assert/strict";
import { batPath, batterReplay, poseAt } from "../src/lib/batterPose.js";

const flight = { t0: 1, marks: [{ key: "bat", label: "Bat", t: 0.5 }], points: [{ t: 0, x: 0, y: 2, z: 9 }, { t: 0.5, x: -0.4, y: 0.6, z: 1 }, { t: 1, x: -8, y: 2, z: 9 }] };
const box = [1000, 2000, 1130, 2340];              // 340 px tall = 1.7 m → 200 px per metre
/** Hands still at (1060, 2150); bat swings from pointing up to across the body. */
const swing = Array.from({ length: 40 }, (_, i) => {
  const a = Math.PI / 2 + (i / 39) * 2, joints = Array(17).fill(null);
  joints[5] = [1050, 2060]; joints[6] = [1080, 2060]; joints[15] = [1040, 2328]; joints[16] = [1090, 2328];
  return { t: 1.2 + i / 60, u: 1060 + Math.cos(a) * 80, v: 2150 - Math.sin(a) * 80, hands: [1060, 2150], joints, bat: "arms" };
});
const ball = { contactT: 1.5, players: { batter: box, batterTrack: [], swing, contact: { t: 1.5, u: 980, v: 2220 } } };

test("at a measured contact the bat points from the hands to the ball", () => {
  const r = batterReplay(ball, flight), p = poseAt(r, 0.5);
  const want = Math.atan2(0.6 - p.hands[1], -0.4 - p.hands[0]);
  assert.ok(Math.abs(Math.atan2(Math.sin(p.bat - want), Math.cos(p.bat - want))) < 0.08);
});

test("the figure is in metres: hands sit where the picture puts them, beside the ball", () => {
  const p = poseAt(batterReplay(ball, flight), 0.5);
  assert.ok(Math.abs(p.hands[0] - (-0.4 + 80 / 200)) < 0.02);
  assert.ok(p.joints[5][1] > 1.2 && p.joints[5][1] < 1.6);
  assert.equal(p.joints[7], null);
});

test("the bat keeps moving as the video shows, and holds still outside the traced part", () => {
  const r = batterReplay(ball, flight);
  assert.ok(poseAt(r, 0.8).bat - poseAt(r, 0.25).bat > 0.8);
  assert.deepEqual(poseAt(r, -5), r.frames[0]);
  assert.deepEqual(poseAt(r, 50), r.frames.at(-1));
});

test("a miss replays the swing with no contact; an untraced batter gives no replay", () => {
  const miss = batterReplay({ ...ball, missed: true, contactT: null }, { ...flight, marks: [] });
  assert.equal(miss.contact, null);
  assert.equal(miss.missed, true);
  assert.equal(batterReplay({ players: { batter: box, swing: [] } }, flight), null);
  assert.equal(batterReplay(ball, null), null);
});

test("the 3D path of the bat's end follows the seen bat and says where it was hidden", () => {
  const rows = swing.map((p, i) => ({ ...p, bat: i > 4 && i < 12 ? "arms" : "seen", reach: 0.86 }));
  const r = batterReplay({ ...ball, players: { ...ball.players, swing: rows } }, flight), path = batPath(r);
  assert.ok(path.length > 50); assert.ok(path.some((p) => p.seen)); assert.ok(path.some((p) => !p.seen));
  const hit = poseAt(r, 0.5);
  assert.ok(Math.abs(hit.dir[2]) < 0.05, "bat and ball are in one plane at the hit");
  for (const p of path) assert.ok(p.toe.every(Number.isFinite) && p.inner.every(Number.isFinite));
  assert.deepEqual(batPath(batterReplay(ball, flight)), [], "a bat that was never seen has no path");
});
