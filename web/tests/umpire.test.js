import test from "node:test";
import assert from "node:assert/strict";
import { contactSurface, fullTossCall, noBallCall, umpireCalls, wideCall } from "../src/lib/umpire.js";

const pick = (ball, id) => umpireCalls(ball).calls.find((c) => c.id === id);
// A batter 320 px tall (200 px per metre), front pad at x=500, with the bat where asked.
const joints = Array(17).fill(null);
Object.assign(joints, { 5: [480, 180], 6: [520, 180], 11: [485, 300], 12: [515, 300], 13: [490, 370], 14: [530, 370], 15: [490, 450], 16: [530, 450] });
const players = (hit, batTo, hands = [440, 260]) => ({
  batter: [420, 140, 580, 460], batterTrack: [], contact: hit && { t: 1, u: hit[0], v: hit[1] },
  swing: [0.98, 1, 1.02].map((t) => ({ t, u: (hands[0] + batTo[0]) / 2, v: (hands[1] + batTo[1]) / 2, hands, joints, bat: "seen" })),
});
const bowl = ({ pitch = 0, impact = 0, at = 0, y = 0.4, verdict = "Hitting middle stump" } = {}) => ({
  confidence: "High", points: { release: { xr: 0, y: 2, z: 18 }, bounce: { xr: pitch, y: 0, z: 6 } },
  impact: { xr: impact, y: 0.45, z: 1.2, source: "crease" }, stumps: { xr: at, y, verdict },
});
const onPad = (over = {}) => ({
  contact: false, distanceFrom: "stumps", exitSpeed: 18, pace: { kmh: 110 }, lengthM: 6,
  deliveryRead: { bounced: true, reached: true, seenS: 0.5 },
  players: players([492, 410], [380, 200]), angles: { bowl: bowl() }, ...over,
});

test("pad first, in line and hitting is out LBW, and stays a button for a person to press", () => {
  const c = pick(onPad({ contact: true }), "lbw");
  assert.equal(c.verdict, "Out"); assert.equal(c.apply, "W"); assert.ok(c.confidence < 0.9);
});
test("LBW is not out when missing, outside leg, off the bat, or off a no-ball", () => {
  assert.equal(pick(onPad({ contact: true, angles: { bowl: bowl({ at: 0.5, verdict: "Missing off stump" }) } }), "lbw").verdict, "Not out");
  assert.equal(pick(onPad({ contact: true, angles: { bowl: bowl({ pitch: -0.4 }) } }), "lbw").verdict, "Not out");
  assert.match(pick(onPad({ contact: true, exitSpeed: 90 }), "lbw").verdict, /hit the bat/);
  assert.match(pick(onPad({ contact: true, crease: { frontFoot: { status: "over", marginM: 0.15, unsureM: 0.05 }, bowler: { status: "detected", confidence: 0.9 } } }), "lbw").verdict, /no-ball/);
});
test("a clipping ball is umpire's call", () => {
  assert.equal(pick(onPad({ contact: true, angles: { bowl: bowl({ at: 0.13, verdict: "Clipping off stump" }) } }), "lbw").verdict, "Umpire's call");
});
test("an untracked ball cannot be judged LBW", () => {
  const c = pick(onPad({ contact: true, angles: { bowl: null } }), "lbw");
  assert.equal(c.verdict, "Can't tell"); assert.equal(c.confidence, null);
});
test("bat and pad are told apart, and closeness is admitted", () => {
  assert.equal(contactSurface(onPad({ contact: true })).surface, "pad");
  assert.equal(contactSurface(onPad({ contact: true, players: players([380, 200], [375, 190]) })).surface, "bat");
  const close = players([478, 400], [476, 415], [470, 260]);
  // Seen over the ball from the bowler's end, the bat is in front of the pad. Not seen there, nobody knows.
  const front = contactSurface(onPad({ contact: true, players: close }));
  assert.equal(front.surface, "bat"); assert.ok(front.confidence < 0.7);
  assert.equal(contactSurface(onPad({ contact: true, players: { ...close, swing: close.swing.map((s) => ({ ...s, bat: "arms" })) } })).surface, "unsure");
  assert.equal(contactSurface(onPad({ contact: true, camera: { end: "batter" }, players: close })).surface, "unsure");
  assert.equal(contactSurface({ missed: true }).surface, "none");
});
test("off the pad is a leg bye, off nothing a bye, off the bat neither", () => {
  assert.equal(pick(onPad({ contact: true }), "bye").apply, "Leg-bye");
  assert.equal(pick(onPad({ missed: true }), "bye").apply, "Bye");
  assert.equal(pick(onPad({ contact: true, exitSpeed: 90 }), "bye").apply, undefined);
});
test("wide on either side, close near the line, never once touched", () => {
  const past = (xr, y = 0.6) => wideCall({ missed: true, distanceFrom: "stumps", angles: { bowl: { crease: { xr, y } } } });
  assert.equal(past(1.3).verdict, "Wide"); assert.equal(past(-0.5).verdict, "Wide");
  assert.equal(past(0.95).verdict, "Close"); assert.equal(past(0.4).verdict, "Not wide");
  assert.match(past(0, 2.3).verdict, /head height/);
  assert.equal(wideCall({ missed: true }).verdict, "Can't tell");
  // Down leg but between the batter's legs and the stumps: near the line it is not a wide.
  const inside = (u) => wideCall({ missed: true, distanceFrom: "stumps", angles: { bowl: { crease: { xr: -0.23, y: 0.3 } } }, path: [{ t: 1, u, v: 400 }],
    crease: { wickets: { striker: { x: [480, 500, 520] } } }, players: { batterTrack: [{ t: 1, box: [500, 140, 640, 460] }] } }).verdict;
  assert.equal(inside(540), "Not wide"); assert.equal(inside(620), "Close");
  assert.equal(wideCall(onPad({ contact: true, angles: { bowl: { crease: { xr: 1.4, y: 0.6 } } } })).verdict, "Not wide");
});
test("full toss needs a followed ball with no bounce", () => {
  assert.equal(fullTossCall({ deliveryRead: { bounced: false, reached: true, seenS: 0.45 } }).verdict, "Full toss");
  assert.equal(fullTossCall({ deliveryRead: { bounced: false, reached: true, seenS: 0.1 } }).verdict, "Can't tell");
  assert.match(fullTossCall({ deliveryRead: { bounced: true, reached: true, seenS: 0.45 } }).verdict, /bounced/);
});
test("no-ball from the foot or a waist-high full toss", () => {
  const foot = (status, marginM) => noBallCall({ crease: { frontFoot: { status, marginM, unsureM: 0.06 }, bowler: { status: "detected", confidence: 0.9 } } });
  assert.match(foot("over", 0.12).verdict, /overstepped/); assert.equal(foot("legal", 0.2).verdict, "Legal");
  assert.equal(foot("close", 0.02).verdict, "Too close to call"); assert.equal(foot("unavailable", null).verdict, "Can't tell");
  const toss = (h) => noBallCall({ deliveryRead: { bounced: false, reached: true, seenS: 0.5 }, angles: { bat: { contactHeightM: h } } }).verdict;
  assert.match(toss(1.4), /above waist/); assert.match(toss(1.05), /waist high/); assert.equal(toss(0.6), "Can't tell");
});
test("bowled only from the stumps, not from the projected path", () => {
  const miss = (more) => pick({ missed: true, angles: { bowl: bowl() }, ...more }, "bowled");
  assert.match(miss({ crease: { stumps: { status: "broken", down: [1] } } }).verdict, /stumps broken/);
  assert.equal(miss({ crease: { stumps: { status: "standing", stumps: 3 } } }).verdict, "Not out");
  assert.equal(miss({}).verdict, "Check the replay");
  assert.match(miss({ wicket: { kind: "bowled", confidence: 0.8 } }).verdict, /Out/);
});
test("a ball entered by hand has no calls, and an empty one decides nothing", () => {
  assert.equal(umpireCalls({ manual: true }), null);
  assert.ok(umpireCalls({}).calls.every((c) => c.tone !== "bad"));
});
test("a held result makes no call from the ball path, but broken stumps still count", () => {
  const held = { ...onPad({ contact: true }), untrusted: true, trustReason: "Ball track too short (4 points)" };
  const r = umpireCalls(held);
  assert.equal(r.calls.length, umpireCalls(onPad()).calls.length);
  assert.deepEqual(r.calls.map((c) => c.id).sort(), umpireCalls(onPad()).calls.map((c) => c.id).sort());
  assert.ok(r.calls.every((c) => c.verdict === "Can't tell" && c.confidence == null && !c.apply));
  const down = umpireCalls({ ...held, crease: { stumps: { status: "broken", down: [1] } } });
  assert.match(down.headline, /stumps broken/);
});
