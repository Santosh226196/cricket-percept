import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { BODY, BONES, SHIRT_NAME, STANCES, STUMP_X, WICKET, battingStance, playerGeometry, runningPose, solve, standBeside, tracedBatter, wicketMesh } from "../src/lib/cricketer.js";
import { poseAt } from "../src/lib/batterPose.js";

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg}: ${a} against ${b}`);
const lengths = (s, side) => ({ upper: s[`upper${side}`].p.distanceTo(s[`fore${side}`].p), thigh: s[`thigh${side}`].p.distanceTo(s[`shin${side}`].p), shin: s[`shin${side}`].p.distanceTo(s[`foot${side}`].p) });

test("the wicket has the size the Laws of Cricket give", () => {
  close(STUMP_X[2] - STUMP_X[0] + 2 * WICKET.radius, 0.2286, 1e-9, "width over the outer edges");
  const box = new THREE.Box3().setFromObject(wicketMesh());
  close(box.max.x - box.min.x, 0.2286, 0.002, "drawn width"); close(box.max.y, 0.711, 0.0145, "drawn height with bails");
  assert.ok(STUMP_X[1] - STUMP_X[0] - 2 * WICKET.radius < 0.0713, "a ball cannot pass between the stumps");
});

test("a player is one body of human size that bends with its bones", () => {
  for (const [role, kit] of [["fielder", "fielding"], ["keeper", "fielding"], ["batter", "batting"]]) {
    const g = playerGeometry(role, { kit, detail: 1.6 }), p = g.attributes.position, w = g.attributes.skinWeight, b = g.attributes.skinIndex;
    g.computeBoundingBox();
    close(g.boundingBox.max.y, BODY.height + 0.03, 0.05, `${role} height`); assert.ok(g.boundingBox.min.y > -0.01, "feet on the ground");
    for (let i = 0; i < p.count; i += 37) { close(w.getX(i) + w.getY(i) + w.getZ(i) + w.getW(i), 1, 1e-4, "weights"); assert.ok(b.getX(i) < BONES.length); assert.ok(Number.isFinite(p.getX(i))); }
    assert.ok(g.attributes.cloth.array.some((v) => v === 1), "has a shirt to carry the name");
  }
  assert.equal(SHIRT_NAME, "CRICCROSS");
});

test("bones keep their length in every stance", () => {
  for (const t of [...Object.values(STANCES).map((f) => f()), runningPose(0.1), runningPose(0.6), battingStance("right"), battingStance("left")]) {
    const s = solve(t);
    for (const side of ["L", "R"]) { const l = lengths(s, side); close(l.upper, BODY.upperArm, 1e-6, "upper arm"); close(l.thigh, BODY.thigh, 1e-6, "thigh"); close(l.shin, BODY.shin, 1e-6, "shin"); assert.ok(s[`foot${side}`].p.y > 0.05, "foot above ground"); }
    for (const b of BONES) assert.ok([...s[b].p.toArray(), ...s[b].q.toArray()].every(Number.isFinite), b);
  }
});

test("both hands hold the bat, and a left-hander mirrors a right-hander", () => {
  const r = battingStance("right"), l = battingStance("left"), a = solve(r), b = solve(l);
  for (const [s, t] of [[a, r], [b, l]]) for (const side of ["L", "R"]) {
    const d = s[`hand${side}`].p.clone().sub(t.bat.at), off = d.addScaledVector(t.bat.dir, -d.dot(t.bat.dir)).length();
    assert.ok(off < 0.1, `wrist ${off.toFixed(3)} m from the handle`);
  }
  close(a.head.p.x, -b.head.p.x, 1e-6, "mirrored head"); close(a.handL.p.x, -b.handR.p.x, 1e-6, "mirrored hands");
});

test("the traced batter keeps the measured bat, and faces the off side", () => {
  const joints = Array(17).fill(null); joints[5] = [0.35, 1.35]; joints[6] = [0.45, 1.34]; joints[7] = [0.2, 1.15]; joints[8] = [0.35, 1.1]; joints[11] = [0.5, 0.88]; joints[12] = [0.55, 0.88]; joints[13] = [0.4, 0.5]; joints[14] = [0.5, 0.48]; joints[15] = [0.42, 0.08]; joints[16] = [0.56, 0.08];
  const frames = [0, 0.1, 0.2].map((t) => ({ t, joints, hands: [0.1, 1], bat: -2 })), replay = { from: 0, to: 0.2, frames }, at = tracedBatter(replay, { hand: "right", z: 1.2, poseAt })(0.1);
  close(at.bat.at.x, 0.1, 1e-9, "hands across"); close(at.bat.at.y, 1, 1e-9, "hands up"); close(at.bat.dir.x, Math.cos(-2), 1e-9, "bat angle");
  const s = solve(at), chest = new THREE.Vector3(0, 0, 1).applyQuaternion(s.chest.q);
  assert.ok(at.shoulderLeft.z > 0.8, "left shoulder towards the bowler"); assert.ok(Math.abs(chest.y) < 0.6);
  // A gap in the tracing must not break the figure.
  const bare = solve(tracedBatter({ ...replay, frames: frames.map((f) => ({ ...f, joints: Array(17).fill(null) })) }, { hand: "left", z: 1, poseAt })(0.1));
  for (const b of BONES) assert.ok(bare[b].p.toArray().every(Number.isFinite), b);
});

test("the batter is drawn beside the contact point, never behind the stumps", () => {
  const move = { atContact: { t: 0.98, x: -0.63, z: -1.34 }, contactT: 0.98, swing: [{ t: 0.9, x: 0.2, y: 1.2, z: -1.34 }, { t: 0.98, x: 0, y: 0.8, z: -1.34 }] }, contact = { x: -0.07, y: 0.69, z: 0.43 };
  const s = standBeside(contact, move, "right");
  close(s.x, -0.63, 1e-9, "keeps the measured gap"); assert.ok(s.z >= 0.3, "in front of the stumps");
  close(move.swing[1].x + s.swing.x, contact.x, 1e-9, "bat at the ball"); close(move.swing[1].y + s.swing.y, contact.y, 1e-9, "bat at the ball's height");
  assert.ok(standBeside(contact, null, "left").x > contact.x, "a left-hander stands on the other side");
  assert.equal(standBeside(null, null), null);
});
