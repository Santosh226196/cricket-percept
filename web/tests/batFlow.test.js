import test from "node:test";
import assert from "node:assert/strict";
import { batAt, batFlow, batHeld, batLine } from "../src/lib/batFlow.js";
import { slimLog } from "../src/lib/matchLog.js";

const M = 100, joints = Array(17).fill(null); joints[5] = [290, 200]; joints[15] = [300, 420];
/** Bat turning from up (behind the shoulder) to down at contact, t = 1. `hidden(i)`: only the arms were seen. */
const swing = (hidden = () => false) => Array.from({ length: 31 }, (_, i) => {
  const a = Math.PI / 2 - (i / 24) * Math.PI, hands = [300, 300];             // 24 = contact
  return { t: 1 + (i - 24) / 60, hands, joints, u: 300 + Math.cos(a) * 0.43 * M, v: 300 - Math.sin(a) * 0.43 * M, ...(hidden(i) ? { bat: "arms" } : { bat: "seen", reach: 0.8 }) };
});
const ball = (rows, more = {}) => ({ contactT: 1, players: { contact: { t: 1 }, swing: rows, ...more } });

test("the bat runs from the hands to where its end is seen, in video pixels", () => {
  const [hands, tip] = batLine({ hands: [300, 300], u: 300, v: 343, bat: "seen", reach: 0.8 });
  assert.deepEqual(hands, [300, 300]); assert.ok(Math.abs(tip[1] - 380) < 1e-6);
  assert.equal(batLine({ hands: [300, 300], u: 300, v: 343, bat: "arms" }), null);
});

test("frames where the bat was hidden are left out and break the path", () => {
  const f = batFlow(ball(swing((i) => i >= 8 && i < 16)));
  assert.equal(f.seen, 23); assert.equal(f.total, 31); assert.equal(f.joined.length, 2);
  assert.equal(f.contactDeg, 0);
  assert.equal(batFlow(ball(swing(() => true))), null);
  assert.equal(batFlow(ball(swing((i) => i === 24 || i === 23 || i === 25))).contactDeg, null, "not seen at contact: no angle");
});

test("the downswing is timed only from a bat that was seen up", () => {
  assert.ok(batFlow(ball(swing())).downswingMs >= 300);
  assert.equal(batFlow(ball(swing((i) => i < 14))).downswingMs, null);
});

test("overlay: this frame's bat and the path so far, nothing where it is hidden", () => {
  const rows = swing((i) => i >= 8 && i < 16);
  assert.ok(batAt(rows, 1).line); assert.equal(batAt(rows, 1).trail.length, 2);
  const gone = batAt(rows, rows[10].t);
  assert.equal(gone.line, null); assert.equal(gone.traced, true);
  assert.equal(batAt(rows, 0.1), null); assert.equal(batAt(null, 1), null);
});

test("pictures of the video come with the bat of their own frame", () => {
  const rows = swing(), img = "data:image/jpeg;base64,AA==";
  const f = batFlow(ball(rows, { stills: { box: [100, 100, 500, 500], frames: [{ t: rows[4].t, img }, { t: 1, img }, { t: 1, img: "http://x" }] } }));
  assert.equal(f.stills.length, 2); assert.equal(f.stills[1].frame.ms, 0); assert.deepEqual(f.box, [100, 100, 500, 500]);
});

test("in 3D a hidden bat comes down behind the hands and goes through in front of them", () => {
  const rows = swing((i) => i > 8 && i < 22), held = batHeld(rows, 1);
  assert.equal(held.length, rows.length); assert.equal(held[15].seen, false); assert.equal(held[24].seen, true);
  assert.ok(held[15].d[2] < -0.6, "away from the camera before the ball");
  held.forEach((h) => assert.ok(Math.abs(Math.hypot(...h.d) - 1) < 1e-9));
  const late = [...rows].reverse().map((p, i) => ({ ...p, t: 1 + i / 60 }));          // back up again, after the ball
  assert.ok(batHeld(late, 0.99)[15].d[2] > 0.6, "towards the camera after it");
  assert.equal(batHeld(swing(() => true), 1), null);
});

test("in 3D a bat that looks short leans, and one that shows its full length does not", () => {
  const rows = swing().map((p) => ({ ...p, reach: p.t < 0.8 ? 0.43 : 0.86 })), held = batHeld(rows, 1);
  assert.ok(Math.abs(held[4].d[2] + Math.sqrt(0.75)) < 0.02); assert.ok(Math.abs(held[24].d[2]) < 1e-9);
  assert.ok(batHeld(rows).every((h) => h.d[2] === 0), "no moment of the ball: no lean is claimed");
});

test("the saved log keeps swing pictures for the last few balls only", () => {
  const log = Array.from({ length: 9 }, () => ({ players: { swing: swing(), stills: { box: [], frames: [] } } }));
  assert.deepEqual(slimLog(log).map((d) => Boolean(d.players.stills)), [false, false, false, true, true, true, true, true, true]);
});
