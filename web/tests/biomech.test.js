import test from "node:test";
import assert from "node:assert/strict";
import { batSpeed3d, biomechanics, jointAngle } from "../src/lib/biomech.js";

const FPS = 60, L = 0.85;
/** A bat turning end-over-end straight at the camera at a known speed: only its length changes. */
function towardsCamera(kmh, H = 320) {
  const pxm = H / 1.6, rate = kmh / 3.6 / L;
  const base = { 0: [0, 1.55], 1: [0.03, 1.57], 2: [-0.03, 1.57], 5: [0.1, 1.35], 6: [-0.1, 1.35], 7: [0.15, 1.08], 8: [-0.15, 1.08], 9: [0.02, 0.86], 10: [-0.02, 0.86], 11: [0.08, 0.85], 12: [-0.08, 0.85], 13: [0.09, 0.45], 14: [-0.09, 0.45], 15: [0.09, 0.08], 16: [-0.09, 0.08] };
  const at = ([x, y]) => [500 + x * pxm, 1000 - y * pxm];
  const joints = Array.from({ length: 17 }, (_, k) => (base[k] ? at(base[k]) : null));
  const hands = at([0, 0.86]), swing = [];
  for (let i = -27; i <= 27; i++) {
    const t = i / FPS, phi = Math.max(-1.4, Math.min(1.4, rate * t)), c = Math.max(0.05, Math.cos(phi));
    swing.push({ t: 1 + t, u: hands[0] + 1, v: hands[1] + 0.4 * pxm, hands, joints, bat: "seen", reach: L * c });
  }
  return { ball: { hand: "right", players: { batter: [420, 1000 - H, 580, 1000], batterTrack: [], swing, contact: { t: 1, u: hands[0], v: hands[1] + 0.7 * pxm } } }, swing };
}

test("bat speed towards the camera is read from how short the bat looks", () => {
  for (const kmh of [50, 90]) {
    const { swing } = towardsCamera(kmh);
    const s = batSpeed3d(swing, 1, {});
    assert.ok(Math.abs(s.kmh - kmh) < kmh * 0.12, `${kmh} read as ${s.kmh}`);
    assert.ok(s.low <= s.kmh && s.high >= s.kmh);
  }
});
test("too few sightings give no speed, and a ball faster than the bat allows is flagged", () => {
  const { swing } = towardsCamera(60);
  assert.equal(batSpeed3d(swing.map((p) => ({ ...p, bat: "arms" })), 1, {}).kmh, null);
  assert.equal(batSpeed3d(swing, 1, { exitSpeed: 150, pace: { kmh: 100 } }).agrees, false);
  assert.equal(batSpeed3d(swing, 1, { exitSpeed: 150, pace: { kmh: 100 } }).kmh, null, "a bat too slow for its ball is not shown");
  assert.equal(batSpeed3d(swing, 1, { exitSpeed: 60, pace: { kmh: 100 } }).agrees, true);
});
test("a still, upright batter reads as still and upright", () => {
  const b = biomechanics(towardsCamera(60).ball);
  assert.equal(b.body.headAcrossCm, 0); assert.ok(Math.abs(b.body.headOffCm) <= 1);
  assert.ok(b.body.frontKneeDeg > 170); assert.ok(b.confidence <= 0.85);
  assert.equal(b.scale, "batter's height");
});
test("lean is read towards the off side for either hand", () => {
  const { ball } = towardsCamera(60);
  for (const p of ball.players.swing) p.joints = p.joints.map((j, k) => (j && k < 5 ? [j[0] - 60, j[1]] : j));
  assert.equal(biomechanics(ball, { hand: "right" }).body.headOffCm, 30);
  assert.equal(biomechanics(ball, { hand: "left" }).body.headOffCm, -30);
});
test("an arm pointing at the camera has no elbow angle", () => {
  const { ball } = towardsCamera(60);
  for (const p of ball.players.swing) { p.joints = [...p.joints]; p.joints[7] = [p.joints[5][0], p.joints[5][1] + 5]; }
  assert.equal(biomechanics(ball).body.frontElbowDeg, null);
});
test("nothing is reported without traced joints or a moment of contact", () => {
  assert.equal(biomechanics(null), null); assert.equal(biomechanics({ players: { swing: [] } }), null);
  const { ball } = towardsCamera(60); delete ball.players.contact;
  assert.equal(biomechanics(ball), null);
  assert.equal(Math.round(jointAngle([0, 0], [1, 0], [1, 1])), 90);
});
